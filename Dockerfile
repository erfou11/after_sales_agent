# TODO（参考你阶段 1 亲手写通的 docker/fastapi_mysql_redis/Dockerfile 独立完成）：
# 1. FROM python:3.11-slim
# 2. WORKDIR /app
# 3. 先 COPY requirements.txt . 并用阿里云 PyPI 镜像装依赖（利用构建层缓存！）：
#    pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt
# 4. 再 COPY . .
# 5. EXPOSE 8000
# 6. CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]