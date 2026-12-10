FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y onnxruntime || true && \
    pip install --no-cache-dir --force-reinstall --no-deps onnxruntime-gpu>=1.19.0

COPY json/ ./json/
COPY models/download_models.sh ./models/download_models.sh
COPY *.py ./

ENV PYTHONUNBUFFERED=1 \
    VIETOCR_DEVICE=cuda \
    VIETOCR_MODEL=vgg_transformer

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

ENTRYPOINT ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
