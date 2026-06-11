# Conference / local demo — Streamlit on port 8501
# Build:  docker build -f demo/Dockerfile -t safegrid-demo .
# Run:    docker run -p 8501:8501 safegrid-demo

FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY safegrid/ safegrid/
COPY demo/ demo/

RUN pip install --no-cache-dir -e ".[demo]"

EXPOSE 8501

CMD [
    "streamlit", "run", "demo/app.py",
    "--server.address=0.0.0.0",
    "--server.port=8501",
    "--server.headless=true",
]
