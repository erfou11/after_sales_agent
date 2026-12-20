"""用本机已有 GGUF 测试。标准输入输出传 JSON，隔离容器不接入公网或主机端口。"""

import argparse
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

PREFIX = "@@LOCAL_CHAT@@"
ALIAS = "qwen-local"
MAX_REQUESTS = 600


def check_pressure():
    """Mac 上只查询当前余量，不调系统，不让评测挤占日常应用。"""
    if sys.platform != "darwin":
        return None
    text = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=5)
    match = re.search(r"free percentage:\s*(\d+)%", text)
    if not match:
        raise RuntimeError("无法核实系统内存压力，暂停本地评测")
    free = int(match[1])
    if free < 18:
        raise RuntimeError(f"内存余量 {free}%，停止本机推理")
    return free


def validate(body, expected_model=ALIAS):
    raw = json.dumps(body, ensure_ascii=False)
    if (
        set(body) != {"model", "messages", "stream", "temperature", "max_tokens", "tools"}
        or body["model"] != expected_model
        or body["stream"] is not False
        or body["temperature"] != 0
        or body["max_tokens"] != 256
        or not body["tools"]
        or len(raw) > 24000
        or re.search(
            r"(?i)AS-[a-f0-9]{32}|ORD-[A-Z0-9]|user_id|ticket_no|order_no|bearer |sk-[a-z0-9]{10}|@|(?<![0-9])1[0-9]{10}(?![0-9])",
            raw,
        )
    ):
        raise RuntimeError("只转交脱敏合成工具请求")


def send(port, secret, body=None):
    # 只连 loopback，不读环境代理、不跟随跳转、不允许容器指定地址和请求头。
    connection = HTTPConnection("127.0.0.1", port, timeout=75)
    headers = {"Authorization": "Bearer " + secret, "Content-Type": "application/json"}
    try:
        if body is None:
            connection.request("GET", "/health", headers=headers)
        else:
            validate(body)
            connection.request(
                "POST", "/v1/chat/completions", json.dumps(body, ensure_ascii=False).encode(), headers
            )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"本机模型 HTTP {response.status}")
        return json.loads(response.read(1024 * 1024))
    finally:
        connection.close()


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@contextmanager
def serve(model):
    exe = shutil.which("llama-server")
    if not exe or not model.is_file() or model.suffix.lower() != ".gguf":
        raise SystemExit("需要本机已有的 llama-server 和 .gguf 文件，不会自动下载")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    secret = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(prefix="consult-eval-") as d:
        key = Path(d) / "key"
        key.write_text(secret + "\n")
        key.chmod(0o600)
        launch = [
            exe,
            "-m",
            str(model),
            "--alias",
            ALIAS,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key-file",
            str(key),
            "-c",
            "4096",
            "-np",
            "1",
            "--threads",
            "4",
            "--threads-batch",
            "4",
            "--fit",
            "on",
            "--fit-target",
            "9216",
            "--cache-ram",
            "0",
            "--reasoning",
            "off",
            "--jinja",
            "--no-webui",
            "--no-slots",
            "--no-warmup",
            "--verbosity",
            "2",
        ]
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "TMPDIR", "LANG"}}
        proc = subprocess.Popen(launch, env=env, stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    ready = send(port, secret)
                except (OSError, RuntimeError):
                    time.sleep(0.4)
                    continue
                if ready.get("status") == "ok":
                    check_pressure()
                    break
            else:
                raise RuntimeError("本机模型没有就绪")
            yield port, secret
        finally:
            stop(proc)


def relay(port, secret, args):
    proc = subprocess.Popen(
        [
            "bash",
            "scripts/lab.sh",
            "run",
            "python",
            "-u",
            "-m",
            "scripts.compare_consult",
            "--mode",
            "local",
            "--model-label",
            args.model.name,
            "--runs",
            str(args.runs),
            *(["--dev"] if args.dev else []),
            *(["--tag", args.tag] if args.tag else []),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=Path(__file__).resolve().parents[1],
    )
    count = 0
    try:
        for line in proc.stdout:
            if not line.startswith(PREFIX):
                print(line.rstrip(), flush=True)
                continue
            if count >= MAX_REQUESTS:
                raise RuntimeError("本地请求总数异常")
            free = check_pressure()
            count += 1
            start = time.monotonic()
            data = send(port, secret, json.loads(line[len(PREFIX) :]))
            elapsed = time.monotonic() - start
            if args.dev or count % 10 == 0:
                print(
                    f"本机推理第 {count} 次，耗时 {elapsed:.2f} 秒，调用前内存余量 {free}%", flush=True
                )
            # 不把服务端环境、原始响应日志等字段传入容器。
            result = {
                k: data[k] for k in ("id", "choices", "model", "created", "object", "usage") if k in data
            }
            print(json.dumps(result, ensure_ascii=False), file=proc.stdin, flush=True)
        if proc.wait():
            raise SystemExit("隔离评测未完成")
        print(f"本机实际推理 {count} 次。")
    finally:
        stop(proc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--runs", type=int, choices=[1, 3], default=3)
    parser.add_argument("--tag")
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r"[a-z0-9-]{1,32}", args.tag):
        parser.error("标签需为小写字母、数字或短横线")
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,150}\.gguf", args.model.name):
        parser.error("请使用标准 GGUF 文件名")
    with serve(args.model.resolve()) as (port, secret):
        relay(port, secret, args)


if __name__ == "__main__":
    main()
