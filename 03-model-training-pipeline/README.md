# Model training

The local workflow reads the [training config](source/config/config.yml), checks the prepared data, builds a speaker-vector cache, and writes a run spec. The launcher uses that spec for one process per GPU.

```text
[config.yml + prepared data] → [Run spec + voice vectors] → [Launcher] → [Run bundle]
```

| Path | Purpose |
| --- | --- |
| `source/config/` | Resolve paths, validate settings, and create session specs |
| `source/core/` | Build, train, checkpoint, restore, and run model inference |
| `source/adapters/` | Support notebook setup, backups, and optional W&B logging |
| `notebook/` | Standalone Kaggle workflow |
| `tests/` | Settings, dataset, sampler, model, lifecycle, and notebook tests |

## Choose a training mode

| Initialization | Behavior |
| --- | --- |
| `scratch` | Start a new model at step 0. |
| `transfer` | Copy compatible text-encoder blocks from the extracted official YourTTS release and start a new run. |
| `resume` | Restore model, optimizer and scheduler state, random state, progress counters, and AMP state when used. |

The full profile uses 50 additional epochs with 5,000 synchronized batch steps each. With two GPUs and 32 clips per GPU, one step processes 64 clips. The sampler keeps a continuous seeded stream across virtual epochs. Set `steps_per_epoch: null` for native-loader epochs.

`checkpoint_<step>.pth` holds training state for resume. `best_model.pth` tracks validation mel loss for inference. Select an explicitly named regular checkpoint to start a separate continuation directory, or let the launcher pick the latest valid checkpoint and continue in the existing run directory.

## Run and verify

- Follow the [local commands](run_commands.md) for CPU smoke, GPU training in tmux, monitoring, and resume.
- Read [configuration and path overrides](configuration.md) before moving data or changing a session budget.
- Use the [notebook guide](notebook/README.md) for Kaggle. The uploaded notebook contains its own runtime and settings.

From the repository root, run `python -m unittest discover -s 03-model-training-pipeline/tests`. Some tests assume the earlier YAML defaults. The notebook sync and export tests still reference the earlier notebook filename. See the notebook guide for the currently included upload.
