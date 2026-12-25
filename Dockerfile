FROM python:3.12-slim
# LightGBM needs the OpenMP runtime, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY app app
COPY guard guard
COPY sim sim
COPY web web
# The database and uploaded photos live on the mounted volume, so they survive a redeploy.
ENV PAWVOTE_DB=/data/app.db PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
EXPOSE 8080
# Only the platform's proxy can reach this port. It is trusted for http/https; the visitor's
# address comes from PAWVOTE_IP_HEADER (see fly.toml), never from X-Forwarded-For.
CMD ["python", "-m", "app.server", "--host", "0.0.0.0", "--port", "8080", "--trust-proxy", "*"]
