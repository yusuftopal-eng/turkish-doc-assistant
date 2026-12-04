# syntax=docker/dockerfile:1
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY samples ./samples
RUN uv sync --frozen --no-dev

RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data
USER app
ENV PATH="/app/.venv/bin:$PATH" DOCQA_DATA_DIR=/app/data
VOLUME ["/app/data"]
EXPOSE 8000
CMD ["uvicorn", "docqa.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
