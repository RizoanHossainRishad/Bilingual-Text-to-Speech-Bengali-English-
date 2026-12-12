# YourTTS speech app

The Streamlit frontend sends text and inference settings to FastAPI. The backend loads a run bundle and returns a WAV. You can use the app on a home PC with a copied run directory and a CPU-capable PyTorch installation.

```text
[Text + language + voice] → [Streamlit] → [FastAPI + checkpoint] → [WAV]
```

## Install and start

From the downloaded repository root, activate `yourtts` and install the app packages after the [base environment setup](../README.md#set-up-on-another-computer):

```bash
python -m pip install -r 05-yourtts-tts-app/backend/requirements.txt \
  -r 05-yourtts-tts-app/frontend/requirements.txt
```

Copy the complete run directory under `runs/`. Include the checkpoint, `config.json`, `speaker_map.json`, `language_map.json`, `speaker_vectors.json`, and `vocabulary.json`. Use `best_model.pth` or an available periodic checkpoint by filename. The inference bundle includes the voice vectors it needs.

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

Choose Bengali or English, select a saved speaker, and enter text. For a pacing comparison, fix the text, speaker, seed, and checkpoint, then compare `length_scale=1.0` with `1.2`. The app also exposes voice and rhythm variation, chunking, pauses, frame limits, and optional manual durations.
