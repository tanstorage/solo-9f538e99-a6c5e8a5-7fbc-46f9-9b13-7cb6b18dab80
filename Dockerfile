FROM python:3.11-slim

WORKDIR /srv/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY tests ./tests

EXPOSE 8000

# 启动演练网页；测试可在容器内以 python -m pytest tests 运行
CMD ["python", "-m", "app.server"]
