FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY safegrid/ safegrid/
COPY scripts/ scripts/
COPY configs/ configs/
COPY tests/ tests/

RUN pip install --no-cache-dir -e ".[dev,tracking]"

ENV WANDB_MODE=disabled
ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "pytest", "tests/", "-q"]
