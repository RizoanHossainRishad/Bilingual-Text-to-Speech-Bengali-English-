# VITS TTS application

Streamlit collects text, speaker choices, and inference settings, then calls FastAPI for the generated WAV. The backend loads the VITS model once and uses the same model construction and inference code as the training package.

```text
[Language, speaker, text, settings] → [Streamlit] → [FastAPI] → [VITS inference] → [WAV]
```

## Model bundle

Obtain a completed run from your own training or an existing run backup. Keep `config.json`, `speaker_map.json`, `language_map.json`, `vocabulary.json`, and the selected checkpoint together. The backend requires these artifacts and uses its own temporary files for synthesis. The bundle can be mounted read-only.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Reports readiness after model initialization. |
| `GET /metadata` | Lists speakers by language, the audio sample rate, and inference defaults and limits. |
| `POST /synthesize` | Accepts `text`, `language`, `speaker`, and optional inference settings. Returns WAV audio for up to 1,000 input characters. |

One request runs through the model at a time. Other synthesis requests receive HTTP 503 while it is busy. Invalid input returns HTTP 422.

## Inference controls

Streamlit remembers settings for each language during the session. To compare Bengali pacing, generate the same sentence with the same speaker and seed at `length_scale` values of `1.0` and `1.2`. The app applies each change to the requested WAV. Training and checkpoint files stay on disk as saved.

| API field | What it controls | Accepted values |
| --- | --- | --- |
| `length_scale` | Speaking pace. Larger values give predicted tokens more time. | 0.25 to 3.0 |
| `inference_noise_scale` | Random variation in the sound of the voice. | 0 to 2.0 |
| `inference_noise_scale_dp` | Random variation in predicted rhythm when the checkpoint uses stochastic durations. | 0 to 2.0 |
| `max_chars` | Maximum characters per generated chunk. | 1 to 160, defaults to 100 |
| `gap_ms` | Silence between generated chunks. | 0 to 2,000 ms, defaults to 120 |
| `max_inference_len` | Maximum decoder frames per chunk. Small values can cut off speech. | 1 to 8,192, or 0 for no cap |
| `seed` | Repeats random choices on the same checkpoint and device. | 0 to 4,294,967,295 |
| `durations` | Manual timing for one text chunk. Supply one nonnegative integer per tokenizer token, including blanks. | 1 to 4,096 frames in total |

Leave a setting out to use its default. Pace and rhythm variation apply when VITS predicts durations. Manual timings bypass that prediction. For example, a checkpoint with blank insertion represents `Hi` with five tokens, so it accepts five frame counts.

Use a speaker ID returned by `GET /metadata`. Send settings as top-level fields in the request body.

```json
{
  "text": "আজ আমি বাংলা বলি।",
  "language": "bn",
  "speaker": "<speaker ID from /metadata>",
  "length_scale": 1.2,
  "seed": 42
}
```

## Local CPU app

From the repository root, create or activate a dedicated environment, then install:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0
python -m pip install -r 05-vits-tts-app/backend/requirements.txt \
  -r 05-vits-tts-app/frontend/requirements.txt
python -m pip install -e .
```

Start the backend with the directory and checkpoint filename for your saved model:

```bash
VITS_RUN_DIR=/absolute/path/to/completed/run VITS_CHECKPOINT=best_model.pth \
  python -m uvicorn vits_tts_backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal with that environment active:

```bash
python -m streamlit run 05-vits-tts-app/frontend/app.py --server.address 127.0.0.1
```

Open [Streamlit](http://127.0.0.1:8501). The default `VITS_API_URL` is `http://127.0.0.1:8000`. Change it in the frontend's environment if the backend uses a different address. For local GPU inference, use CUDA PyTorch wheels and `VITS_DEVICE=cuda:0` with an available GPU.

## Docker Compose

From the repository root, copy the example into a local config and set `VITS_MODEL_DIR` to an absolute path on the Docker host. The mounted files need read permissions for container UID 10001.

```bash
cp 05-vits-tts-app/.env.example 05-vits-tts-app/.env
docker compose --env-file 05-vits-tts-app/.env -f 05-vits-tts-app/docker-compose.yml config --quiet
docker compose --env-file 05-vits-tts-app/.env -f 05-vits-tts-app/docker-compose.yml up --build
```

Compose mounts the model bundle read-only and publishes the UI and API to loopback. Both builds use the repository root as their context. The build context allowlist admits the required source, app, and packaging files. Docker configuration was validated separately from container execution.

For NVIDIA deployment, install a CUDA 12.4-compatible host driver and the NVIDIA Container Toolkit. Set `VITS_GPU_ID` to a dedicated host device and layer the GPU override over the same Compose file:

```bash
docker compose --env-file 05-vits-tts-app/.env \
  -f 05-vits-tts-app/docker-compose.yml \
  -f 05-vits-tts-app/docker-compose.gpu.yml up --build
```

The override builds with CUDA PyTorch wheels and exposes the selected GPU to FastAPI as `cuda:0`. [Docker GPU reservations](https://docs.docker.com/compose/how-tos/gpu-support/)
