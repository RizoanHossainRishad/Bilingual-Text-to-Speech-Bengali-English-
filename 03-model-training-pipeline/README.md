# Model training pipeline

The training package builds the bilingual Coqui VITS model, launches one CUDA worker per visible GPU, and manages full-state checkpoints. The text path uses an audited character inventory. Speaker and language embeddings condition the model, which produces 22,050 Hz audio. [Architecture details](../01-model-architecture-analysis/README.md)

## Environment setup

Use a dedicated Python environment. The local configuration was developed with Python 3.13 and the CUDA 12.4 PyTorch 2.6.0 wheels. GPU training supports one or two NVIDIA CUDA GPUs. Check driver compatibility and free GPU memory before selecting a batch size.

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0
python -m pip install -r 03-model-training-pipeline/requirements.txt
python -m pip install -e .
python -m unittest discover -s 03-model-training-pipeline/tests
```

The editable install maps the numbered folders to the existing Python package names. Run commands from the repository root. Relative runtime paths in YAML resolve from stage 3. By default, stage 2 holds the prepared dataset, and stage 3 holds new `runs/` outputs. Use an absolute `data_root` to reuse a pre-existing prepared dataset.

## Configuration and initialization

Edit [train.yml](source/config/train.yml) or supply a partial YAML override with `--config`. Workflow settings include GPU IDs, per-GPU batch sizes, worker count, epoch count, learning rates, mixed precision, and checkpoint retention.

| Initialization | Behavior |
| --- | --- |
| `scratch` | Initialize the bilingual architecture with fresh weights. |
| `transfer` | Resolve the configured revision of `tts-hub/vits-en-vctk`, validate audio settings, and load compatible acoustic weights into the posterior encoder, flow, and waveform decoder. |
| `resume` | Point `resume_dir` at a saved run. Verify the dataset fingerprint, IDs, vocabulary, GPU count, and checkpoint state, then continue for `epochs_per_session` additional epochs. |

The launcher selects the highest valid periodic checkpoint or a valid best checkpoint fallback. Set `checkpoint_path` to an absolute path or a filename relative to `resume_dir` to select one directly. Resume restores both optimizers and schedulers, the AMP scaler when enabled, and the completed epoch and global step. It reuses the saved batch sizes and precision, and writes a new run directory.

### Virtual epochs

Set `steps_per_epoch` to a positive number to run that many batches per rank, or to `null` to use a full dataset pass. Ranks receive separate slices of a deterministic shuffled global batch, with padding at the end of a pass. Validation, eligible scheduler updates, and checkpoint decisions run at epoch boundaries. Changing the number of steps in a virtual epoch changes how often those boundaries occur per training batch.

Use these settings for a short resume check when two GPUs are available:

```yaml
mode: smoke
init_mode: scratch
gpu_ids: '0,1'
epochs_per_session: 2
steps_per_epoch: 10
save_every_n_epochs: 1
```

After the first run reaches step 20, set `init_mode: resume` and set `resume_dir` to that run. A further two epochs should reach step 40. The notebook describes how to check both rank logs.

## Launch and monitor

Follow [run_commands.md](run_commands.md) for the tmux workflow. Validate the data audit before passing `--approve-data`. Rank zero writes periodic and final checkpoints and keeps the configured number of periodic checkpoints. Press `Ctrl+C` once for a graceful stop at the next epoch boundary.

TensorBoard events and worker logs live in the run directory. If TensorBoard is installed, view the events with:

```bash
python -m tensorboard.main --logdir 03-model-training-pipeline/runs
```

W&B is optional. Install `wandb` in your training environment and set `wandb.mode` to `offline` or `online` in YAML. Online tracking reads `WANDB_API_KEY` from the environment or Kaggle Secrets.

## Kaggle and the notebook

Open the [standalone notebook](notebook/vits-training.ipynb). Run through cell 22 to emit the project files. Generation defaults to `.vits_project/` locally or `/kaggle/working/vits_project/` on Kaggle. Set `VITS_PROJECT_DIR` to choose another destination.

For Kaggle training, enable Internet and select a GPU accelerator, then enable the optional dependency setup in the notebook. Prepare or reuse the data, review the audit, generate a run spec at cell 34, and launch at cell 36. For a terminal-based run, use the printed project and spec paths in tmux. The notebook's backup cell can archive checkpoints and companion files to retain between Kaggle sessions.

After editing package files in the repository, refresh the embedded sources from the repository root:

```bash
python 03-model-training-pipeline/scripts/sync_notebook.py
```

## Known limitations

The launcher uses Linux file locks and CUDA training workers. Exact resume depends on matching prepared data, vocabulary, and rank count. Older incomplete checkpoints may contain model weights suitable for inference while lacking optimizer, scheduler, or AMP state for full resume. A completed model bundle is required for application inference.
