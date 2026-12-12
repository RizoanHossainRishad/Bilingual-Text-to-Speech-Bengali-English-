# VITS — Bilingual Bengali-English Text-to-Speech

**An end-to-end, multi-speaker text-to-speech system using VITS, developed for Bengali and English speech synthesis.**

`Python` · `PyTorch` · `Coqui TTS` · `FastAPI` · `Streamlit` · `Docker Compose`

> **Project status:** Model training is in progress. The synthesis app and Compose configuration are available. Speech quality evaluation, inference benchmarks, and container runtime validation are pending.

## Project Overview

This project focuses on developing a bilingual, multi-speaker Text-to-Speech (TTS) system using VITS (Variational Inference with adversarial learning for end-to-end Text-to-Speech).

The project covers the complete machine learning lifecycle, including architecture research, dataset preparation, transfer learning, distributed model training, performance evaluation, optimization and application deployment.

The primary objective is to generate intelligible, natural Bengali and English speech through a single language-conditioned and speaker-conditioned model. A bilingual system serves readers and speakers who use both languages across educational, accessibility, and application workflows. VITS was selected for end-to-end waveform generation, learned alignment, and support for conditioning in the existing Coqui implementation.

### Project Highlights

| Specification | Details |
|---|---|
| Architecture | VITS |
| Framework | Coqui TTS / PyTorch |
| Languages | Bengali and English |
| Prepared dataset | 68.49 hours across training and validation |
| Usable audio samples | 75,342 |
| Dataset speakers | 195 |
| Model parameters | 86,627,044 in the recorded training run |
| Audio sampling rate | 22,050 Hz |
| Tokenization | Character-based |
| Conditioning | 256-dimensional speaker and 4-dimensional language embeddings |
| Pretrained base | `tts-hub/vits-en-vctk` |
| Acoustic transfer | 31,979,008 of 86,627,044 state elements (36.92%) |
| Distributed training | Multi-GPU DDP |
| Backend | FastAPI |
| Frontend | Streamlit |

The dataset report, trainer log, and transfer report support these values. The transfer report recorded 100% tensor and element coverage in the posterior encoder, flow, and waveform decoder. State-element coverage measures the transferred state dictionary. The parameter count comes from the trainer log.

## System Architecture

```text
[Private Bengali and English data] → [Prepare and audit] → [Train VITS]
                                                               ↓
[Streamlit] ↔ [FastAPI] → [Shared inference] ← [Checkpoint and metadata]
                                                       ↓
                                             [Evaluation planned]
```

## Project Structure

| Directory | Description |
|---|---|
| [`01-model-architecture-analysis/`](01-model-architecture-analysis/README.md) | Research papers, architecture studies and technical documentation. |
| [`02-data-preparation-pipeline/`](02-data-preparation-pipeline/README.md) | Dataset acquisition, validation, preprocessing and data preparation. |
| [`03-model-training-pipeline/`](03-model-training-pipeline/README.md) | Model architecture, training configuration, notebooks, distributed training and tests. |
| [`04-model-optimization/`](04-model-optimization/README.md) | Model evaluation, optimization experiments and inference benchmarks. |
| [`05-vits-tts-app/`](05-vits-tts-app/README.md) | Backend, frontend and application deployment. |
| [`assets/`](assets/README.md) | Audio demonstrations, training curves and application screenshots. |

## Dataset

The model uses prepared Bengali and English speech datasets hosted on Hugging Face.

| Metric | Bengali | English | Total |
|---|---:|---:|---:|
| Original samples | 47,018 | 28,561 | 75,579 |
| Training samples | 45,966 | 27,891 | 73,857 |
| Validation samples | 939 | 546 | 1,485 |
| Usable samples | 46,905 | 28,437 | 75,342 |
| Audio duration | 43.49 h | 25.00 h | 68.49 h |
| Speakers | 15 | 180 | 195 |

The preparation pipeline includes audio validation, resampling, duplicate detection, speaker-aware splitting and character vocabulary auditing.

Access to the private source datasets requires appropriate Hugging Face permissions. Compatible prepared data can be reused by configuring its existing path. [Data preparation guide](02-data-preparation-pipeline/README.md)

## Features

### Model and Training

- Single bilingual VITS architecture.
- Multi-speaker and language conditioning.
- Character-based Bengali-English text representation.
- Pretrained acoustic weight transfer.
- Distributed multi-GPU training.
- Mixed-precision training.
- Configurable virtual epochs.
- Stateful checkpoint restoration.
- Automatic checkpoint retention.
- TensorBoard and optional Weights & Biases monitoring.

### Text-to-Speech Application

- Bengali and English language selection.
- Speaker selection.
- Text-to-speech generation through a REST API.
- Audio playback.
- WAV file download.

### Planned Features

- Comprehensive speech quality evaluation.
- Inference latency and throughput optimization.
- Validation of the CPU and GPU container builds and startup.
- Production load testing.

## Model Performance

Model training is in progress. The table tracks planned evaluation on held-out speech and text. CPU unit tests cover preprocessing and training-state behavior. An in-process CPU check exercised the app with a synthetic checkpoint. Speech quality remains to be evaluated on a trained checkpoint.

| Metric | Bengali | English |
|---|---|---|
| Character Error Rate (CER) | Pending | Pending |
| Word Error Rate (WER) | Pending | Pending |
| Mean Opinion Score (MOS) | Pending | Pending |
| Speaker similarity | Pending | Pending |
| Real-Time Factor (RTF) | Pending | Pending |

### Audio Demonstrations

Generated speech samples will be published for the following evaluation categories.

| Evaluation category | Bengali | English |
|---|---|---|
| Pronunciation accuracy | Pending | Pending |
| Statement and question intonation | Pending | Pending |
| Long-form synthesis | Pending | Pending |
| Speaker consistency | Pending | Pending |
| Speech naturalness | Pending | Pending |

Mixed-language synthesis and cross-language speaker generalization will be evaluated separately.

### Training Results

Training and validation loss curves, alignment visualizations and checkpoint comparisons will be published following model evaluation.

## Getting Started

### Prerequisites

- Python environment compatible with the pinned dependencies.
- Git if cloning the repository.
- PyTorch with compatible CUDA support for GPU training.
- Hugging Face access token for private datasets.
- A trained model checkpoint for inference.

### Environment setup

Copy the clone URL from the repository you have access to and set it as `REPOSITORY_URL`. The target branch is `vits`.

```bash
git clone --branch vits "$REPOSITORY_URL" Vits-TTS
cd Vits-TTS
python -m venv .venv
source .venv/bin/activate
```

Follow the device-specific PyTorch and package installation steps for [training](03-model-training-pipeline/README.md#environment-setup) or for the [app](05-vits-tts-app/README.md#local-cpu-app). The project uses an editable install for local development. Set private data credentials through `HF_TOKEN` or a local `.env` file.

### Preparing the Dataset

The data preparation pipeline downloads or reads the source datasets, validates audio, creates train and validation splits, and generates the dataset manifest and vocabulary audit.

Run `python -m data_pipeline` after setting up the environment and sources. For the schema, split policy, and generated files, see the [data guide](02-data-preparation-pipeline/README.md).

### Training the Model

The training pipeline supports training from scratch, pretrained weight transfer and checkpoint-based resume.

Training parameters are managed through YAML configuration.

See the [training guide](03-model-training-pipeline/README.md) for local GPU and Kaggle setup, or the [tmux commands](03-model-training-pipeline/run_commands.md) to launch an existing prepared dataset.

## Running VITS Inference

```text
[Text and saved speaker] → [VITS checkpoint] → [Play or download WAV]
                                            ↳ [Optional UTMOSv2 score]
```

Open PowerShell at the downloaded or cloned repository root, where `pyproject.toml` is located. Use a completed run or restored backup containing `config.json`, `speaker_map.json`, `language_map.json`, `vocabulary.json`, and a checkpoint together. Replace `my-run` below with your run directory and set `VITS_CHECKPOINT` to the filename to load.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0
.\.venv\Scripts\python.exe -m pip install -r 05-vits-tts-app/backend/requirements.txt -r 05-vits-tts-app/frontend/requirements.txt -e .
$env:VITS_RUN_DIR = './03-model-training-pipeline/runs/my-run'
$env:VITS_CHECKPOINT = 'best_model.pth'
$env:VITS_DEVICE = 'cpu'
.\.venv\Scripts\python.exe -m uvicorn vits_tts_backend.main:app --host 127.0.0.1 --port 8000
```

Start Streamlit in a second terminal at the repository root.

```powershell
.\.venv\Scripts\python.exe -m streamlit run 05-vits-tts-app/frontend/app.py --server.address 127.0.0.1
```

Open [VITS Inference](http://127.0.0.1:8501) and choose a language and saved speaker. The page shows the loaded filename, saved step and epoch when available, and device. Each clip keeps the metadata from its synthesis response. Restart FastAPI to load a newer `best_model.pth` or switch checkpoints.

| Result | Definition |
| --- | --- |
| Audio duration and sample rate | The final WAV frame count divided by its sample rate, and that rate in Hz. |
| Request latency | Streamlit wall time from sending the request until it receives the full WAV. |
| Server synthesis time | Backend time for text processing, generation, and WAV encoding. |
| Model inference time | Time spent inside the VITS model across all chunks, including completion of CUDA work. |
| Real-time factor (RTF) | Server synthesis seconds divided by WAV duration. One second of synthesis for four seconds of audio is `0.25×`. |
| UTMOSv2 and scoring time | Optional predicted naturalness and separate backend scoring time, including first-use model loading. Bengali scores are exploratory. |

Install the optional scorer, then set these variables in the FastAPI terminal before starting or restarting the backend. The first score loads the pinned official v1.3.0 model on CPU and may download weights. [UTMOSv2 release](https://github.com/sarulab-speech/UTMOSv2/releases/tag/v1.3.0)

```powershell
.\.venv\Scripts\python.exe -m pip install -r 05-vits-tts-app/backend/requirements-utmosv2.txt
$env:VITS_ENABLE_UTMOSV2 = '1'
$env:VITS_UTMOSV2_DEVICE = 'cpu'
```

See the [application guide](05-vits-tts-app/README.md) for Bash commands, GPU and Docker setup, and the scorer weights revision.

## Model Optimization

Model optimization will focus on:

- Inference latency.
- Real-Time Factor.
- CPU and GPU memory consumption.
- Request throughput.
- Audio quality preservation.
- Performance under concurrent requests.

Optimization techniques will be evaluated against a fixed checkpoint and held-out suite before adoption. [Evaluation methodology](04-model-optimization/README.md)

## Research and References

- [VITS paper, ICML 2021](https://proceedings.mlr.press/v139/kim21f.html)
- [Official VITS Implementation](https://github.com/jaywalnut310/vits)
- [Coqui TTS](https://github.com/idiap/coqui-ai-TTS)

## Limitations

- Final speech quality metrics are not yet available.
- Code-switching performance has not been established.
- Cross-language speaker generalization requires further evaluation.
- Production inference benchmarks are pending.
- Source dataset access requires authorization.

## Contact

For technical questions, suggestions or collaboration, open a GitHub issue.

GitHub: [RizoanHossainRishad](https://github.com/RizoanHossainRishad)
