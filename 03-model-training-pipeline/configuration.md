# Configuration

The local repository reads `03-model-training-pipeline/source/config/config.yml`. Paths resolve from the repository root, including when `--config` selects a YAML file elsewhere. A local config loaded with `--config` must contain the complete set of settings.

| Setting | Purpose |
| --- | --- |
| `mode`, `smoke` | Select the smoke or full profile. Smoke overlays the settings from its block. |
| `init_mode`, `resume_dir`, `checkpoint_path` | Choose scratch, transfer, or full-state resume. |
| `data_root`, `output_dir`, `asset_root` | Default to `data/prepared`, `runs`, and `assets/models`. |
| `gpu_ids` | One or two indices as a quoted string, or `cpu`. |
| `batch_size`, `eval_batch_size`, `workers` | Per-worker batch sizes and loader worker count. Edit the YAML to change repository batch sizes. |
| `epochs_per_session`, `steps_per_epoch` | Additional epochs per session and synchronized steps per epoch. |
| `save_every_n_epochs`, `keep_last_n_checkpoints` | Regular checkpoint interval and retention. |
| `mixed_precision`, `lr_gen`, `lr_disc` | CUDA FP16 and generator and discriminator learning rates. |
| `model`, `audio` | Model architecture and audio settings. |
| `wandb` | Logging mode, project, and optional entity. |

Set local path overrides in your shell, such as `export YOURTTS_DATA_ROOT=/path/to/prepared-data`. The loader also reads `YOURTTS_MODE`, `YOURTTS_INIT_MODE`, `YOURTTS_GPU_IDS`, `YOURTTS_OUTPUT_DIR`, `YOURTTS_ASSET_ROOT`, `YOURTTS_RESUME_DIR`, `YOURTTS_CHECKPOINT_PATH`, `YOURTTS_TRANSFER_DIR`, `YOURTTS_EPOCHS_PER_SESSION`, `YOURTTS_STEPS_PER_EPOCH`, `YOURTTS_KEEP_LAST_N_CHECKPOINTS`, and `YOURTTS_WANDB_MODE`. `YOURTTS_VECTOR_DEVICE=cuda` opts into GPU extraction when building the run spec.

Put credential values in the root `.env` or the file selected by `YOURTTS_ENV_FILE`. The local `.env` loader reads `HF_TOKEN` and `WANDB_API_KEY`. Set other overrides in the shell or YAML. For a machine-specific YAML, copy the default to `config.local.yml` and use `python -m source.config.run_spec --config config.local.yml`. Git ignores `*.local.yml` and `*.local.yaml`.

A generated spec contains resolved paths. Generate a fresh spec when moving a run. Resume requires matching dataset and vector fingerprints, model configuration, vocabulary, batch sizes, device count, and precision. Keep the original run spec beside the checkpoint because the new spec compares its settings with the saved run. [Training commands](run_commands.md)
