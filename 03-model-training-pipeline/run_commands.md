# Local YourTTS training commands

Run these Bash commands from the root of the downloaded repository with the [local environment installed](../README.md#set-up-on-another-computer). Work inside `yourtts` throughout. The default input is `data/prepared/`. If your prepared data is elsewhere, set its directory on the machine where you run training.

```bash
conda activate yourtts
# Optional when the manifest and WAVs live outside data/prepared/
# export YOURTTS_DATA_ROOT="/absolute/path/to/prepared-data"
python -m source.config.run_spec --prepare-only
```

The preflight prepares or audits the dataset. It does not extract voices or start training. See the [data preparation guide](../02-data-preparation-pipeline/README.md) if you need to acquire the corpus.

## Full run on one or two GPUs

Start a tmux shell from the project root:

```bash
tmux new -s yourtts
```

Run inside the session. Set `YOURTTS_DATA_ROOT` there if you keep the data outside the checkout. Use `0,1` for two GPUs or change it to `0` for one GPU on a fresh run.

```bash
conda activate yourtts
export YOURTTS_MODE=full YOURTTS_INIT_MODE=scratch YOURTTS_GPU_IDS=0,1

SPEC=$(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  YOURTTS_VECTOR_DEVICE=cuda OMP_NUM_THREADS=2 \
  python -m source.config.run_spec) &&
  python -m source.core.launch --spec "$SPEC"
```

The temporary device mask applies only to speaker-vector extraction. The launcher uses `YOURTTS_GPU_IDS` from the generated spec. Set the shell override to the indices returned by `nvidia-smi -L` when using different devices, and set the extraction mask to the device you wish to use for voice vectors.

The YAML defaults to 50 epochs × 5,000 steps and per-GPU batches of 32 train and 16 eval. Adjust the YAML for the memory available on your PC before generating the spec. A compatible completed vector cache skips extraction. When extraction is interrupted, the incomplete cache is discarded.

| Action | Command or control |
| --- | --- |
| Detach while training runs | **Ctrl-b**, then **d** |
| Reattach | `tmux attach -t yourtts` |
| Request an epoch-boundary save and stop | Press **Ctrl-c** once while the launcher is running |
| Follow a worker log | `tail -f "runs/<run-directory>/trainer_0_log.txt"` |
| Open local TensorBoard | `python -m tensorboard.main --logdir runs --host 127.0.0.1` |

## CPU smoke run

Use a compatible prepared dataset and run from the project root. The smoke profile selects a small bilingual subset and defaults to two epochs of ten steps.

```bash
SPEC=$(YOURTTS_MODE=smoke YOURTTS_INIT_MODE=scratch YOURTTS_GPU_IDS=cpu \
  python -m source.config.run_spec) &&
  python -m source.core.launch --spec "$SPEC"
```

The launcher prints the output folder on completion. To check Bengali and English synthesis, pass the folder it printed to `python -m source.core.listen "runs/<run-directory>"`.

## Resume from a completed checkpoint

Copy the complete run directory, prepared dataset, and matching vector cache if continuing on another computer. Use the same profile, number of GPUs, per-device batches, model settings, and precision. A two-GPU run requires two GPUs for full-state resume. Its saved run can be used for inference on one GPU or CPU.

Open a fresh tmux shell in the repository root and set the run directory to the one you copied:

```bash
conda activate yourtts
export YOURTTS_MODE=full YOURTTS_GPU_IDS=0,1
export YOURTTS_INIT_MODE=resume
export YOURTTS_RESUME_DIR="runs/<run-directory>"
export YOURTTS_EPOCHS_PER_SESSION=10

SPEC=$(python -m source.config.run_spec) &&
  python -m source.core.launch --spec "$SPEC"
```

The example adds ten epochs. The launcher picks the latest valid regular checkpoint and continues in the run directory. To branch from a specific regular checkpoint, set `YOURTTS_CHECKPOINT_PATH` to its filename or full path. This creates a separate run directory. For smoke resume, select the smoke profile and the original device count. Set `YOURTTS_GPU_IDS=cpu` for a CPU smoke checkpoint.

## Transfer or use W&B

For transfer, extract the official YourTTS release to a local folder and use `YOURTTS_INIT_MODE=transfer` and `YOURTTS_TRANSFER_DIR` in the full-run command. Check the release license before reuse. [Official YourTTS release](https://github.com/coqui-ai/TTS/releases/tag/v0.10.1_models)

Use `YOURTTS_WANDB_MODE=offline` to log W&B data locally or `online` and set `WANDB_API_KEY` in your root `.env`. With `disabled`, use the local TensorBoard logs.
