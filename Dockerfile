FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-vie \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir uv
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra paddle-ocr --extra mcp \
    && uv pip install --python /app/.venv/bin/python --index-url \
      https://www.paddlepaddle.org.cn/packages/stable/cpu/ "paddlepaddle==3.2.0"
COPY app/ ./app/
COPY skills/ ./skills/
COPY config/mcp_servers.example.json ./config/mcp_servers.example.json
COPY demo_data/ ./demo_data/

RUN useradd --create-home --uid 10001 agentic
USER agentic

EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
