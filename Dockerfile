FROM python:3.11-slim

WORKDIR /srv/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY conftest.py ./conftest.py
COPY app ./app
COPY tests ./tests
COPY scripts ./scripts

EXPOSE 8000

# 启动演练网页；测试可在容器内以 python -m pytest tests 运行；
# 交错送批/坏帧重送试跑：python scripts/trial_batch.py --base-url http://127.0.0.1:8000
CMD ["python", "-m", "app.server"]
