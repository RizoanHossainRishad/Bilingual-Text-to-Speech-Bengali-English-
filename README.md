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
- Git.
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

## Running the Text-to-Speech Application

The application consists of a FastAPI backend and a Streamlit frontend.

```text
User → Frontend → FastAPI → VITS Model → WAV Audio
```

A compatible model checkpoint, model configuration, vocabulary and speaker/language mappings are required.

The application allows users to select a language and speaker, enter text, generate speech, listen to the output and download the resulting WAV file.

Use a completed local training run or a restored backup as the model bundle. Start FastAPI and Streamlit locally, or use the read-only model mount with Docker Compose. [Application guide](05-vits-tts-app/README.md)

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
