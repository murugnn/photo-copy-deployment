FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=5000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    git \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir dlib-bin==20.0.1.post1 && \
    pip install --no-cache-dir --no-deps face-recognition==1.3.0 && \
    grep -v -E '^(dlib==|face-recognition==)' requirements.txt > /tmp/req-rest.txt && \
    MAKEFLAGS="-j1" CMAKE_BUILD_PARALLEL_LEVEL=1 pip install --no-cache-dir -r /tmp/req-rest.txt && \
    rm -f /tmp/req-rest.txt

COPY . .

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 5000)}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers=${WEB_CONCURRENCY:-1} --threads=${GUNICORN_THREADS:-2} --timeout=90 app:app"]
