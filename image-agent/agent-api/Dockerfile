FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    IMAGE_DIR=/data/images

WORKDIR /srv

# The default Linux torch wheel bundles CUDA, so no CUDA base image is needed.
# The host just needs an NVIDIA driver + NVIDIA Container Toolkit.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app

RUN useradd -m app && mkdir -p /models /data/images && chown -R app:app /models /data /srv
USER app

EXPOSE 8000

# First start downloads the model, so allow a long start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

# ONE worker: sessions live in this process's memory (see README).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
