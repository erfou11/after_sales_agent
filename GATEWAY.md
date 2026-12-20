# 从售后项目看网关

[网关使用与切换](https://github.com/erfou11/llm_gateway) · [联调实测](https://github.com/erfou11/llm_gateway/blob/main/reports/联调与混合压测.md)

**学习时先打开 [8090 模拟页](http://127.0.0.1:8090/)。** 售后服务接上百炼后，向 8000 端口的问答、流式聊天接口发消息会使用模型额度。无密钥复测请用[独立回放](https://github.com/erfou11/llm_gateway/blob/main/reports/联调与混合压测.md#自己复现)。

| 想看什么 | 代码入口 | 可以观察到什么 |
| --- | --- | --- |
| 问题怎么进入分诊 | [graph.py](app/agent/graph.py#L38) → [structured.py](app/llm/structured.py#L67) | 分诊结果决定下一个节点，分诊本身会发出模型请求 |
| 如何选择地址和凭证 | [config.py](app/config.py#L28) | 配置内部地址和虚拟 Key 时，对话使用网关。两个都不配时使用原来的直连配置 |
| 哪些问题可以复用 | [service.py](app/rag/service.py#L79) | 先检索和重排。仅对符合条件的单轮规则请求加 `X-Cache: policy` |
| HTTP 入口 | [main.py](app/main.py#L51) | `POST /policies/ask` 只查规则，`POST /chat/stream` 单独检查聊天流。请求体用 `{"query":"仅退款超过多少元要人工复核？"}` |
| 工具结果如何送回模型 | [tool_loop.py](app/llm/tool_loop.py#L72) | 旧工具循环使用非流式函数调用。网关只转发报文，函数由应用执行。它与状态图内直接调用的 MCP 工具分开 |
| 怎样查是不是命中 | [测试](tests/test_gateway_integration.py) | 经网关生成的规则回答里有 `gateway.request_id`、`route`、`cache` 和 `tokens`。前置拒答不会调用生成模型 |

## 两个独立服务

在同级目录保留 `after_sales_agent` 和 `llm_gateway`。从两个项目共同的父目录运行 `python3 llm_gateway/scripts/link_sales.py`，会使用本机售后 `.env` 中原有的模型配置和现有 `policies_v1` 索引。只想恢复原来的对话直连，运行 `python3 llm_gateway/scripts/link_sales.py --direct`。这个操作保留业务库和网关记录，仍可能发生模型费用。

新电脑如果只复现压测，无需填写真实密钥，也无需运行数据导入脚本。要做真实规则问答，应先检查 [store.py](app/rag/store.py#L58) 和 [chunker.py](app/rag/chunker.py#L2)。原来的 `ingest_policies` 会删除同名索引后重建，且向量化会调用服务商。已有可用索引时请勿为复测网关而重新导入。

`.env.gateway` 由联动脚本管理，不进版本库。不要打印或分享解析后的 Compose 配置。若宿主机直接启动 Python，程序只读取进程环境和 `.env`，`.env.gateway` 由 Compose 注入 web 容器。
