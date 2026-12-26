FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=5000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN mkdir -p /tmp/dlib && \
    pip install --no-cache-dir "setuptools<81" wheel && \
    pip download --no-deps --no-binary=:all: -d /tmp/dlib dlib==20.0.0 && \
    tar -xzf /tmp/dlib/dlib-*.tar.gz -C /tmp/dlib && \
    cd /tmp/dlib/dlib-* && \
    CMAKE_BUILD_PARALLEL_LEVEL=1 python setup.py install --no USE_AVX_INSTRUCTIONS --no USE_SSE4_INSTRUCTIONS --compiler-flags "-O2 -mtune=generic" && \
    cd /app && rm -rf /tmp/dlib && \
    pip install --no-cache-dir --no-deps face-recognition==1.3.0 && \
    grep -v -E '^(dlib==|face-recognition==|hnswlib)' requirements.txt > /tmp/req-rest.txt && \
    pip install --no-cache-dir -r /tmp/req-rest.txt && \
    rm -f /tmp/req-rest.txt

COPY . .

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 5000)}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers=${WEB_CONCURRENCY:-1} --threads=${GUNICORN_THREADS:-2} --timeout=90 app:app"]
