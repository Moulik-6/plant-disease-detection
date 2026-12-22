# Production Dockerfile for AgriScan Plant Disease Detection API
# CPU inference image - no checkpoint weights baked into the image.

FROM python:3.13-slim

# Prevent Python from writing .pyc files and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_MODE=ensemble \
    APP_BACKEND=onnx \
    APP_ONNX_DIR=/workspace/runs/onnx_3fam_v3 \
    APP_CALIBRATION=/workspace/results/v3_ensemble_eval.json \
    APP_ORT_ALLOW_SPINNING=0 \
    APP_ORT_INTRA_OP_THREADS=4 \
    APP_ORT_INTER_OP_THREADS=1 \
    APP_DEVICE=cpu \
    APP_DB=/workspace/data/app.db

WORKDIR /workspace

# Install system libraries needed by OpenCV and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU wheels followed by app requirements
COPY requirements-app.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install --no-cache-dir -r requirements-app.txt

# Create non-root application user and runtime directories
RUN useradd -u 1000 -m -s /bin/bash appuser && \
    mkdir -p /workspace/data /workspace/app/uploads /workspace/results/stage2/calibration /workspace/results/stage3 && \
    chown -R appuser:appuser /workspace

# Copy application & inference modules (weights/data excluded via .dockerignore)
COPY --chown=appuser:appuser ml/src /workspace/ml/src
COPY --chown=appuser:appuser ml/analysis /workspace/ml/analysis
COPY --chown=appuser:appuser ml/configs /workspace/ml/configs
COPY --chown=appuser:appuser results/stage2/calibration/*.json /workspace/results/stage2/calibration/
COPY --chown=appuser:appuser results/stage3/*.json /workspace/results/stage3/
COPY --chown=appuser:appuser results/v3_*.json /workspace/results/
COPY --chown=appuser:appuser app /workspace/app

USER appuser

EXPOSE 8000

# Mount v3 ONNX bundle (runs/onnx_3fam_v3) or v2 checkpoints via volume at runtime: -v $(pwd)/runs:/workspace/runs:ro
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
