# QuGEN (QSwin Explorer): one container serving the API and the built frontend.
#   docker build -t qugen .
#   docker run -p 7860:7860 qugen
# Every checkpoint in model_artifacts/ is used automatically (QSWIN_WEIGHTS=auto); datasets
# without one run on random weights. --build-arg WEIGHTS=random forces random weights.
FROM python:3.11-slim

# CPU-only PyTorch keeps the image small (~1 GB instead of ~6 GB). For a GPU host,
# use an NVIDIA CUDA base image and the matching PyTorch wheel index instead.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt gunicorn

COPY backend backend
COPY frontend/dist frontend/dist
COPY model_artifacts model_artifacts

ARG WEIGHTS=auto
ENV QSWIN_WEIGHTS=${WEIGHTS} \
    PORT=7860 \
    PYTHONUNBUFFERED=1
EXPOSE 7860
WORKDIR /app/backend

# One worker on purpose: runs, step-mode pauses and captured attention live in that
# worker's memory. Threads serve several visitors at once; --timeout 0 keeps
# step-mode streams open while a presenter pauses.
CMD gunicorn --workers 1 --threads 16 --timeout 0 --bind 0.0.0.0:${PORT} app:app
