# Train in Kaggle

Import [yourtts-updated (3).ipynb](yourtts-updated%20%283%29.ipynb) as a private Kaggle notebook. Enable Internet and choose **GPU T4 ×2** to match the uploaded two-device defaults. Each code cell has notes above it explaining what it does.

```text
[Settings] → [Write project files] → [Set up and check CUDA]
    → [Prepare data] → [Extract voice vectors] → [Train] → [Listen and back up]
```

## Settings in the included upload

| Setting | Current default or behavior |
| --- | --- |
| `PROFILE` / `INIT_MODE` | Full dataset from scratch. |
| `GPU_IDS` | `0,1`. The full profile uses the first selected GPU for speaker-vector extraction. |
| Session budget | 50 epochs × 5,000 steps. Kaggle can end the session sooner. |
| Batches | 32 train and 16 eval per GPU. The later batch check asserts those values. |
| Regular retention | Keep the latest 3 periodic checkpoints. |
| `WANDB_MODE` | `online` in the bundled `yourtts_finetune` project. Grant access to `WANDB_API_KEY` or select `disabled`. |
| `WRITE_BACKUP_ZIP` | Enabled when the final backup cell runs. |

The first two settings cells both assign the full-run budget and batch-size overrides. Change both when adjusting those values. For a smoke run, use `PROFILE='smoke'`, set both batch overrides to 2 train and 1 eval, and adjust or skip the fixed batch assertions. Set `RESUME_SMOKE=True` if you also want the automatic resume check.

## Data, runtime, and backups

Leave the data paths blank to use the pinned private Bengali and English Hub datasets, and grant the notebook access to a read-only `HF_TOKEN` Kaggle Secret. To use attached data, set `DATA_ROOT` to the prepared directory with `manifest.json` and `wav/` or set both `BN_PARQUET` and `EN_PARQUET`.

The notebook exports to `/kaggle/working/yourtts_project` by default and uses uv with Python 3.12 and CUDA 12.4 PyTorch and TorchAudio 2.6.0. Its runtime preflight checks the selected devices, followed by a separate install cell for `six`. The export writes a root `config.yml`. For a direct CLI call from that export, set `YOURTTS_INIT_MODE=scratch` or another valid initialization mode. The notebook itself supplies that override.

For another Kaggle session, attach the previous run or backup ZIP. Keep the same prepared data and matching encoder and vector cache, then set `INIT_MODE='resume'`, `RESUME_FROM`, `DATA_ROOT`, and `ASSET_ROOT`. The checkpoint ZIP carries the run and metadata. Save the prepared data and vector cache separately. Resume from the latest complete regular checkpoint if the session ends before the backup cell.

## Run on your own computer

Use the [repository training commands](../run_commands.md) and repository YAML directly. They read paths from your checkout. The Kaggle notebook is a standalone workflow with its own embedded code and defaults.
