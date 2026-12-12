# YourTTS Inference

The Streamlit frontend sends text and inference settings to FastAPI. The backend loads a run bundle and returns a WAV. You can use the app on a home PC with a copied run directory and a CPU-capable PyTorch installation.

```text
[Saved speaker] ──────────────────────────────┐
[Reference WAV] → [Local speaker encoder] ────┤
[Text + language] ────────────────────────────┴→ [YourTTS] → [WAV] → [Optional UTMOSv2]
```

## Install and start

From the downloaded repository root, activate `yourtts` and install the app packages after the [base environment setup](../README.md#set-up-on-another-computer). For a standalone CPU app setup on Windows, follow the [PowerShell commands](../README.md#run-yourtts-inference).

```bash
python -m pip install -r 05-yourtts-tts-app/backend/requirements.txt \
  -r 05-yourtts-tts-app/frontend/requirements.txt
```

Copy the complete run directory under `runs/`. Include the checkpoint, `config.json`, `speaker_map.json`, `language_map.json`, `speaker_vectors.json`, and `vocabulary.json`. Use `best_model.pth` or an available periodic checkpoint by filename. FastAPI captures the filename and available step and epoch from the loaded checkpoint. Restart the backend to load a replacement file. Each generated clip keeps its own checkpoint metadata.

```bash
YOURTTS_RUN_DIR="runs/<run-directory>" \
YOURTTS_CHECKPOINT=best_model.pth YOURTTS_DEVICE=cpu \
python -m uvicorn yourtts_backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal from the repository root:

```bash
conda activate yourtts
YOURTTS_API_URL=http://127.0.0.1:8000 \
  python -m streamlit run 05-yourtts-tts-app/frontend/app.py \
  --server.address 127.0.0.1
```

Open Streamlit at `http://127.0.0.1:8501`. If you select a different FastAPI port, set `YOURTTS_API_URL` to match. To use GPU inference, set `YOURTTS_DEVICE=cuda:0` on a system with CUDA PyTorch and available GPU memory.

## Choose a voice

| Voice source | Setup |
| --- | --- |
| Saved speaker | Choose a language and a voice from the run bundle. This is the default. |
| Reference audio | Choose the output language and upload a mono WAV with audible speech, 0.4 to 6.2 seconds long and at most 8 MiB. The backend prepares it as training audio and extracts one d-vector locally. |

For reference mode, copy the training encoder's `model_se.pth.tar` and `config_se.json` to `assets/models/`, or set `YOURTTS_ENCODER_DIR` to their directory before starting FastAPI. To fetch and verify a fresh copy from the official Coqui release, run this once from the repository root.

```bash
python -c "from data_pipeline.vectors import encoder_assets; encoder_assets('assets/models')"
```

Reference mode verifies both checksums before first use and loads the encoder on CPU. The saved-speaker mode uses the vectors bundled with the run. Both modes support pace, voice and rhythm variation, chunking, pauses, frame limits, seed, and manual durations.

| Endpoint | Request and response |
| --- | --- |
| `GET /metadata` | Loaded checkpoint filename, saved counters, device, speakers, and controls. |
| `POST /synthesize` | Existing JSON fields `text`, `language`, `speaker`, and optional inference settings. Returns `audio/wav`. |
| `POST /synthesize/reference` | Multipart `settings` field containing JSON with `text`, `language`, and optional controls, plus a `reference` WAV file. Returns `audio/wav`. |
| `POST /score/utmosv2` | Raw generated WAV as `audio/wav`. Returns predicted MOS and scoring seconds. |

## Result metrics

| Metric | Definition |
| --- | --- |
| Duration and sample rate | Final WAV frame count divided by the WAV sample rate, and that rate in Hz. |
| Request latency | Streamlit wall time through receipt of the full WAV. This includes reference upload and preparation when used. |
| Server synthesis time | Backend wall time for text processing, generation, and final WAV encoding. |
| Model inference time | Sum of the YourTTS model call times across chunks, with CUDA work synchronized. |
| Real-time factor (RTF) | Server synthesis seconds divided by WAV duration. One second for four seconds of audio is `0.25×`. |
| Reference preparation time | Backend WAV validation, preprocessing, and speaker-vector extraction, including first-use encoder loading. |
| Predicted naturalness and scoring time | UTMOSv2 prediction on the MOS scale and separate backend scoring time, including first-use scorer loading. |

The WAV routes send checkpoint metadata and backend metrics in `X-YourTTS-*` response headers. The RTF uses the synthesis clock, which starts after reference preparation. Scoring runs on demand after synthesis. The backend handles one model job at a time.

## Optional UTMOSv2 scoring

Install the scorer in the FastAPI environment and export the options before starting the backend.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torchvision==0.21.0
python -m pip install -r 05-yourtts-tts-app/backend/requirements-utmosv2.txt
export YOURTTS_ENABLE_UTMOSV2=1
export YOURTTS_UTMOSV2_DEVICE=cpu
```

Use the matching torchvision wheel index for a CUDA PyTorch environment. The scorer uses official UTMOSv2 v1.3.0 at implementation commit `14a281c6072d6fad2bf31f992ed2e60304400075` and `fold0_s42_best_model.pth` at weights revision `506474f2b33dc77c234d668cc419be1861899cad`. The first score may download the checkpoint and backbone weights. The backend scores the same WAV bytes used for playback and download. Bengali scores are exploratory. [Official implementation](https://github.com/sarulab-speech/UTMOSv2/commit/14a281c6072d6fad2bf31f992ed2e60304400075), [Weights revision](https://huggingface.co/sarulab-speech/UTMOSv2/commit/506474f2b33dc77c234d668cc419be1861899cad)

## Tests

```bash
python -m pip install httpx==0.28.1
python -m unittest discover -s 05-yourtts-tts-app/tests
```
