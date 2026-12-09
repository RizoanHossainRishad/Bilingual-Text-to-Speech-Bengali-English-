FROM python:3.13-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY 05-vits-tts-app/backend/requirements.txt /tmp/backend-requirements.txt
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" \
        torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 \
    && python -m pip install --no-cache-dir -r /tmp/backend-requirements.txt

COPY pyproject.toml ./
COPY 02-data-preparation-pipeline/data_pipeline/*.py ./02-data-preparation-pipeline/data_pipeline/
COPY 03-model-training-pipeline/source/ ./03-model-training-pipeline/source/
COPY 05-vits-tts-app/backend/*.py ./05-vits-tts-app/backend/
RUN python -m pip install --no-cache-dir --no-deps . \
    && useradd --create-home --uid 10001 app

USER app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "vits_tts_backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
