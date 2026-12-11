FROM python:3.11.9-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /workspace
COPY requirements-lock.txt ./
RUN python -m pip install --no-cache-dir --requirement requirements-lock.txt
COPY . .
CMD ["python", "-m", "scripts.reproduce_v3", "--smoke"]