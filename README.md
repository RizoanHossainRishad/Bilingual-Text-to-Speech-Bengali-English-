# Bengali and English YourTTS

Train one multilingual, multi-speaker YourTTS model and synthesize Bengali and English speech with Coqui VITS. The pipeline prepares audio and text, extracts a 512-dimensional voice vector from each selected recording, trains the model, and serves WAV output through a CLI or a FastAPI and Streamlit app.

```text
[WAVs + transcripts] → [Prepared manifest] → [Speaker-vector cache]
                                                      ↓
[Bengali and English WAVs] ← [CLI or speech app] ← [Training checkpoints]
```

## Repository map

| Directory | Contents |
| --- | --- |
| `01-model-architecture-analysis/` | [Research paper, pipeline diagram, and study guide](01-model-architecture-analysis/README.md) |
| `02-data-preparation-pipeline/` | [Manifest preparation, split checks, and speaker vectors](02-data-preparation-pipeline/README.md) |
| `03-model-training-pipeline/` | [Configuration, training, resume, tests, and notebook](03-model-training-pipeline/README.md) |
| `04-model-optimization/` | [Evaluation plan, pruning, and quantization](04-model-optimization/README.md) |
| `05-yourtts-tts-app/` | [FastAPI backend and Streamlit frontend](05-yourtts-tts-app/README.md) |
| `assets/` | [Shareable assets and local model cache layout](assets/README.md) |

## Set up on another computer

Run the Bash commands from the root of the repository you downloaded. Use Linux or a Linux environment such as WSL2. GPU training requires an NVIDIA CUDA device visible to Python. CPU smoke training and CPU inference are also available.

```bash
conda create -n yourtts python=3.13 pip
conda activate yourtts

python -m pip install torch==2.6.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r 03-model-training-pipeline/requirements.txt
python -m pip install -e .
python -m pip check
```

For a CPU-only install, use `https://download.pytorch.org/whl/cpu` as the PyTorch wheel index. The editable install resolves the repository packages from the current checkout. If you previously exported a custom `PYTHONPATH` pointing to another checkout, clear it in the training shell with `unset PYTHONPATH`.

### Bring your data and artifacts

| What you want to do | What to place in the new checkout |
| --- | --- |
| Train with your existing data | Copy the prepared folder to `data/prepared/` with `manifest.json` and `wav/` together. |
| Train with data stored elsewhere | Set `YOURTTS_DATA_ROOT` to the folder on that computer. |
| Resume a run from another computer | Copy the complete run directory to `runs/`, the same prepared data to `data/prepared/`, and the matching encoder and vector cache to `assets/models/`. Generate a new run spec there. |
| Generate speech from a checkpoint | Copy the full run directory and point the CLI or app at it. The inference bundle already carries its speaker vectors. |
| Prepare from the private Hub sources or use online W&B | Copy `.env.example` to `.env` and fill in the keys you need locally. |

The default paths in the [training config](03-model-training-pipeline/source/config/config.yml) are relative to the checkout. Git ignores private data, model artifacts, backups, and credentials, so transfer them separately. See the [data guide](02-data-preparation-pipeline/README.md) for Parquet sources and dataset checks.

## Train locally

Check that the configured dataset can be loaded:

```bash
python -m source.config.run_spec --prepare-only
```

Start a tmux session from the repository root. Run the following inside the session after activating `yourtts`. GPU 0 extracts the speaker vectors, then the launcher uses the devices set in the YAML.

```bash
SPEC=$(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  YOURTTS_VECTOR_DEVICE=cuda OMP_NUM_THREADS=2 \
  python -m source.config.run_spec) &&
  python -m source.core.launch --spec "$SPEC"
```

| Full-run defaults | Value |
| --- | --- |
| Initialization | Scratch |
| Training devices | GPUs `0,1` |
| Per-GPU batches | 32 train and 16 eval |
| Training budget | 50 epochs × 5,000 steps, for 250,000 planned steps |
| Checkpoints | One regular checkpoint per epoch, three retained, plus the best validation mel-loss model |
| Logging | TensorBoard, with W&B disabled by default |

On a single-GPU PC, set `YOURTTS_GPU_IDS=0` for a fresh run. Choose per-device batch sizes that fit the available VRAM in the YAML. Use `YOURTTS_MODE=smoke` for a short check. The [training commands](03-model-training-pipeline/run_commands.md) cover tmux, CPU smoke, one or two GPUs, monitoring, resume, and transfer.

## Train on Kaggle

Import [yourtts-updated (3).ipynb](03-model-training-pipeline/notebook/yourtts-updated%20%283%29.ipynb) as a private notebook and follow the [Kaggle guide](03-model-training-pipeline/notebook/README.md). This upload has its own full-run, batch, and W&B defaults. It writes and runs its own project in Kaggle.

## Listen and evaluate

```bash
python -m source.core.listen "runs/<run-directory>"
```

The CLI uses `best_model.pth` and writes `bn.wav` and `en.wav` in the run directory. For interactive synthesis and adjustable inference settings, follow the [app guide](05-yourtts-tts-app/README.md).

The audited dataset has 75,342 clips from 195 speakers. Local CPU smoke validation covered speaker vectors, a training step, checkpoints, and audio generation in both languages. A two-GPU local run reached training steps. Full-run completion and held-out speech-quality results remain pending. See the [evaluation plan](04-model-optimization/README.md) for metrics and benchmark procedure.
