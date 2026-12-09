# Local training commands

```text
[Activate environment] → [Review data] → [Generate run spec] → [Launch in tmux]
```

1. From the repository root, activate the dedicated environment and check available GPUs.

   ```bash
   source .venv/bin/activate
   nvidia-smi -L
   ```

2. Point `source/config/train.yml` under stage 3 at your prepared dataset, or run `python -m data_pipeline` to prepare one. Review its reports. Run `tmux new-session -s vits-next` from the repository root.

3. Inside tmux, from the repository root, run:

   ```bash
   source .venv/bin/activate
   SPEC_PATH="$(python -m source.config.run_spec --approve-data)" &&
     python -m source.core.launch --spec "$SPEC_PATH" --gpus 0,1
   ```

   Use `--config /path/to/override.yml` on the run-spec command for a separate set of settings. Use `--gpus 0` after setting `gpu_ids` to `'0'` for a single-card fresh run.

| Action | Command |
| --- | --- |
| Detach and keep training | Press `Ctrl+B`, then `D` |
| Return to the training terminal | `tmux attach -t vits-next` |
| Save and stop at an epoch boundary | Press `Ctrl+C` once and wait for the launcher confirmation |
| Find the current output folder | Read `active_run.json` next to the printed spec |
| Read worker logs | Open `trainer_0_log.txt` or `trainer_1_log.txt` in the run folder |

For resume, set `init_mode: resume` and point `resume_dir` to the previous run. Generate a new spec. Verify that its new output directory is distinct from the run you are using as input. See the [training guide](README.md) for compatibility requirements.
