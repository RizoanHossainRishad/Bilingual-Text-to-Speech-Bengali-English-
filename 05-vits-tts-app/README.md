# VITS Inference

Streamlit collects text, speaker choices, and inference settings, then calls FastAPI for the generated WAV. The backend loads the VITS model once and uses the same model construction and inference code as the training package.

```text
[Language, speaker, text, settings] → [FastAPI and VITS] → [Play or download WAV]
                                                        ↳ [Optional local UTMOSv2 score]
```

## Model bundle

Obtain a completed run from your own training or an existing run backup. Keep `config.json`, `speaker_map.json`, `language_map.json`, `vocabulary.json`, and the selected checkpoint together. Set `VITS_RUN_DIR` to that directory and `VITS_CHECKPOINT` to the filename inside it, such as `best_model.pth` or `checkpoint_20000.pth`. The bundle can be mounted read-only.

FastAPI reads the weights and saved training counters together at startup. The page shows the loaded filename, step and epoch when saved, and device. Restart FastAPI to load a replacement `best_model.pth`. Previously generated clips retain their original checkpoint metadata.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Reports readiness after model initialization. |
| `GET /metadata` | Returns the loaded `checkpoint`, speakers by language, sample rate, inference settings, and `utmosv2_enabled`. |
| `POST /synthesize` | Accepts `text`, `language`, `speaker`, and optional inference settings as JSON. Returns `audio/wav` for up to 1,000 input characters with metrics in response headers. |
| `POST /score/utmosv2` | Accepts the raw PCM WAV as `audio/wav` up to 64 MiB. Returns `predicted_mos` and `scoring_seconds` as JSON. |

The backend runs one synthesis or scoring job at a time. Concurrent jobs receive HTTP 503 while the model is busy. Invalid input returns HTTP 422. The score endpoint also returns HTTP 503 when the scorer is disabled or unavailable.

## Result metrics

| Metric | Definition | WAV response header |
| --- | --- | --- |
| Checkpoint | JSON with the loaded `filename`, `device`, and any saved `step` and `epoch`. | `X-VITS-Checkpoint` |
| Audio duration | Final WAV frame count divided by its sample rate. Includes pauses between chunks. | `X-VITS-Audio-Seconds` |
| Sample rate | Sample rate read from the final WAV, in Hz. | `X-VITS-Sample-Rate` |
| Request latency | Streamlit wall time through receipt of the full WAV. | Measured in Streamlit |
| Server synthesis time | Backend wall time through text processing, generation, and final WAV encoding. | `X-VITS-Synthesis-Seconds` |
| Model inference time | Sum of the VITS call times across chunks. CUDA timings wait for each chunk's work to finish. | `X-VITS-Model-Inference-Seconds` |
| Real-time factor (RTF) | Server synthesis seconds divided by audio duration. One second of synthesis for four seconds of audio is `0.25×`. | `X-VITS-RTF` |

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

Open a terminal at the downloaded or cloned repository root, where `pyproject.toml` is located. For PowerShell commands, see the [root README](../README.md#running-vits-inference). In Bash, create a dedicated environment and install the app.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0
python -m pip install -r 05-vits-tts-app/backend/requirements.txt \
  -r 05-vits-tts-app/frontend/requirements.txt
python -m pip install -e .
```

Start the backend with your run directory and checkpoint filename. Replace `my-run` with the directory that contains your bundle.

```bash
VITS_RUN_DIR=./03-model-training-pipeline/runs/my-run VITS_CHECKPOINT=best_model.pth VITS_DEVICE=cpu \
  python -m uvicorn vits_tts_backend.main:app --host 127.0.0.1 --port 8000
```

Start Streamlit in a second terminal at the repository root.

```bash
source .venv/bin/activate
python -m streamlit run 05-vits-tts-app/frontend/app.py --server.address 127.0.0.1
```

Open [Streamlit](http://127.0.0.1:8501). The default `VITS_API_URL` is `http://127.0.0.1:8000`. Change it in the frontend's environment if the backend uses a different address. For local GPU inference, use CUDA PyTorch wheels and `VITS_DEVICE=cuda:0` with an available GPU.

## Optional UTMOSv2 scoring

Install the pinned optional requirements in the same environment as FastAPI. Export the variables before starting or restarting the backend.

```bash
python -m pip install -r 05-vits-tts-app/backend/requirements-utmosv2.txt
export VITS_ENABLE_UTMOSV2=1
export VITS_UTMOSV2_DEVICE=cpu
```

The app uses the official SaruLab release `v1.3.0` at commit `14a281c6072d6fad2bf31f992ed2e60304400075` with `fold0_s42_best_model.pth` from weights revision `506474f2b33dc77c234d668cc419be1861899cad` on Hugging Face. The first score may download this 819 MB checkpoint and the upstream backbone files. Subsequent requests reuse the loaded scorer. [Pinned implementation](https://github.com/sarulab-speech/UTMOSv2/commit/14a281c6072d6fad2bf31f992ed2e60304400075), [Weights revision](https://huggingface.co/sarulab-speech/UTMOSv2/commit/506474f2b33dc77c234d668cc419be1861899cad)

Generate a clip and click **Score with UTMOSv2**. FastAPI scores the same WAV bytes used for playback and download. The result shows predicted naturalness on the mean opinion score (MOS) scale and backend scoring time, including model loading on first use. Treat Bengali scores as exploratory. Playback and download are available if scoring fails. [UTMOSv2 paper](https://arxiv.org/abs/2409.09305)

## Tests

Install the app dependencies above and `httpx` for the FastAPI test client. Run from the repository root.

```bash
python -m pip install httpx==0.28.1
python -m unittest discover -s 05-vits-tts-app/tests
python -m unittest discover -s 03-model-training-pipeline/tests -p test_inference.py
```

## Docker Compose

From the repository root, copy the example into a local config and set `VITS_MODEL_DIR` to your run directory. The example path is relative to `05-vits-tts-app`, which contains the Compose file. The mounted files need read permissions for container UID 10001. [Docker Compose bind mounts](https://docs.docker.com/reference/compose-file/container-spec/#volumes)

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
