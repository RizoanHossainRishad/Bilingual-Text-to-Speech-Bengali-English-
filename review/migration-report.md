# VITS repository migration report

## A. Summary

The VITS project is implemented as five numbered stages in a source-only review workspace. Preprocessing, model construction, pretrained weight normalization and transfer, training behavior, checkpoint handling, and both app implementations were preserved. The migration reorganizes those files, adds a reproducible package layout and Docker configuration, and documents the model and workflow.

## B. Workspaces and Git

| Item | Observation |
| --- | --- |
| Original workspace | `/mnt/newworkspace/rizoan/Vits-TTS` |
| Isolated review workspace | `/mnt/newworkspace/rizoan/Vits-TTS-restructured` |
| Requested integration branch | `vits` |
| Review branch | `vits-restructure`, initialized with an empty Git history and an empty index |
| Original branch, remotes, and status | The original `.git` directory appeared empty in the execution sandbox. Git could not read the repository state or create a worktree from it. The review workspace was built from a whitelist of the files actually present, including the updated root README and training YAML. |
| Original source verification | All 29 copied source and documentation files matched their original files after the migration. |

## C. Resulting structure

```text
Vits-TTS/
├── 01-model-architecture-analysis/
│   ├── README.md
│   ├── papers/README.md
│   ├── diagrams/vits-flow.md
│   └── study-notes/bilingual-transfer.md
├── 02-data-preparation-pipeline/
│   ├── README.md
│   ├── data_pipeline/{__init__.py,__main__.py,pipeline.py}
│   └── diagrams/data-pipeline.svg
├── 03-model-training-pipeline/
│   ├── README.md
│   ├── notebook/{vits-training.ipynb,export-readme.md}
│   ├── source/
│   │   ├── adapters/{api.py,wandb_logging.py}
│   │   ├── config/{settings.py,train.yml,run_spec.py}
│   │   └── core/{model.py,inference.py,train_vits.py,launch.py,training_session.py}
│   ├── scripts/sync_notebook.py
│   ├── tests/
│   ├── runs/ (local runtime outputs)
│   ├── requirements.txt
│   └── run_commands.md
├── 04-model-optimization/
│   ├── README.md
│   ├── benchmarks/
│   ├── experiments/
│   └── results/
├── 05-vits-tts-app/
│   ├── README.md
│   ├── backend/{__init__.py,main.py,requirements.txt,Dockerfile}
│   ├── frontend/{app.py,requirements.txt,Dockerfile}
│   ├── docker-compose.yml
│   ├── docker-compose.gpu.yml
│   └── .env.example
├── assets/
│   ├── README.md
│   ├── audio-samples/{bengali/,english/}
│   ├── training-curves/
│   └── screenshots/
├── pyproject.toml
├── .dockerignore
├── .gitignore
├── AGENTS.md
└── README.md
```

## D. File migration

| Original path | New path | Action | Reason |
| --- | --- | --- | --- |
| `data_pipeline/*.py` | `02-data-preparation-pipeline/data_pipeline/` | Move unchanged | Keep the data package and CLI together. |
| `source/core/` | `03-model-training-pipeline/source/core/` | Move unchanged | Share the model, inference engine, checkpoint semantics, and launcher. |
| `source/config/` | `03-model-training-pipeline/source/config/` | Move, update default data path and document path anchor | Keep relative paths centered on the training stage. |
| `source/adapters/wandb_logging.py` | `03-model-training-pipeline/source/adapters/wandb_logging.py` | Move unchanged | Keep metrics alongside training. |
| `source/adapters/api.py` | `05-vits-tts-app/backend/main.py` | Move unchanged and keep an import shim | Preserve HTTP behavior and the existing Uvicorn command. |
| `source/pages/synthesize.py` | `05-vits-tts-app/frontend/app.py` | Move unchanged | Keep the HTTP client and UI separate from the model. |
| `notebook/vits-training.ipynb` | `03-model-training-pipeline/notebook/vits-training.ipynb` | Move and regenerate | Retain the standalone export and cell order. |
| `scripts/sync_notebook.py` | `03-model-training-pipeline/scripts/sync_notebook.py` | Move and update | Map canonical source files from numbered stages into the flat export. |
| `tests/` | `03-model-training-pipeline/tests/` | Move unchanged | Retain all 21 existing CPU tests and their assertions. |
| `requirements.txt` | Stage 3 training requirements and stage 5 backend/frontend requirements | Split | Keep app dependencies separate while preserving direct pins. |
| `run_commands.md` | `03-model-training-pipeline/run_commands.md` | Move and rewrite | Use the package entry points and avoid stale run IDs. |
| Root README, AGENTS, and Git ignore rules | Same paths | Update | Document stage responsibilities, contributor workflows, and artifact exclusions. |
| Research notes, diagrams, packaging, Compose, and asset folders | New stage-specific paths | Add | Supply the repository and deployment structure for review. |

## E. Architectural decisions

```text
[Stage 2 data] → [Stage 3 training] → [Saved model bundle]
                                            ↓
[Stage 5 Streamlit] → [FastAPI] → [Stage 3 shared inference] → [WAV]
```

- Setuptools assigns the existing `data_pipeline` and `source` import names to the numbered directories. The backend is installed as `vits_tts_backend`. The compatibility import `source.adapters.api:app` still resolves to the same app. An editable install is the local CLI entry point and keeps relative YAML paths anchored to stage 3.
- Stage 2's preparation CLI reads stage 3 settings. Training and inference share stage 2's normalization and JSON helpers. FastAPI imports the inference engine, and Streamlit uses HTTP only. Serving needs the model bundle and its metadata files.
- The notebook embeds the canonical sources under the old flat import layout. Its export rewrites the default data and run paths for standalone use, including Kaggle, and preserves an existing edited YAML.
- Both Docker builds use the repository root context with an allowlist. The backend packages the shared code and mounts its model bundle read-only. A separate Compose override installs CUDA wheels and reserves one GPU. The frontend image installs UI dependencies only.
- The recorded dataset counts match the source README. The training log reported 86,627,044 model parameters. The separate transfer report recorded 31,979,008 of 86,627,044 state elements (36.92%) and full coverage of the three intended acoustic modules.

## F. Verification

| Verification | Result | Detail |
| --- | --- | --- |
| Baseline CPU suite | Passed | `python -B -m unittest discover -s tests` in the untouched source snapshot, 21 tests. |
| Relocated CPU suite | Passed | `python -B -m unittest discover -s 03-model-training-pipeline/tests` in the isolated editable environment, 21 tests. |
| Training compatibility | Passed by comparison and unit tests | 14 relocated implementation and test files matched byte-for-byte. All YAML values matched except the default dataset path. |
| Packaging | Passed | Offline editable install in a new virtual environment. Built a wheel from the Docker source subset, installed it with `--no-deps` in a clean virtual environment, and checked top-level imports and YAML package data. |
| CLI and paths | Passed | The data, run-spec, and launcher `--help` commands worked outside the repo cwd. A synthetic manifest generated a spec, and two mocked workers received the expected rank, GPU visibility, and stage 3 working directory. |
| Notebook | Passed | `python -B 03-model-training-pipeline/scripts/sync_notebook.py` produced the same digest on repeat. The notebook passed the official Jupyter v4.5 JSON schema, every code cell compiled, and 25 files exported in each of the local and simulated Kaggle paths. A portable scratch spec stayed under the export root. |
| FastAPI and Streamlit | Passed in process | A synthetic Coqui CPU checkpoint generated WAVs for both languages with no dataset mounted. Checked readiness, metadata, HTTP 422, and HTTP 503. Streamlit rendered language and speaker choices, playback, and download. |
| Docker config | Passed | `docker compose config --format json` parsed CPU and GPU configurations. Verified the build root, backend URL, read-only bind, and GPU reservation. |
| Repository review | Passed | 24 Python files compiled. SVG XML, relative Markdown links, Bash examples, Git ignores, and `git diff --check` passed. `git apply --check` accepted the patch, and replay in a disposable baseline copy reproduced all 58 review files byte-for-byte. |
| Live execution | Pending | GPU training, GPU inference, image builds, container startup, real Kaggle training, and speech quality on real checkpoints were outside the runtime verification scope. |

Notebook schema reference: [Jupyter nbformat v4.5](https://github.com/jupyter/nbformat/blob/v5.10.4/nbformat/v4/nbformat.v4.5.schema.json).

## G. Training safety

The existing run metadata points to the original dataset at `data_pipeline/data` and the original output under `runs/`. At inspection time its run directory had trainer logs and no completed-rank markers. The host PIDs and working directories were outside the visible process namespace. A read-only tmux pane listing was denied by the sandbox socket policy.

All changes and dependency installs were inside the isolated workspace or its adjacent verification environments. The original datasets, checkpoints, logs, configs, and Python environment were accessed read-only where needed. There were no process signals, branch changes in the original workspace, container launches, or additional GPU workloads.

## H. Limitations and assumptions

- The original Git index, branch, and remotes were unavailable. The patch's baseline is the inspected source snapshot, which can include uncommitted files.
- Package installation was verified offline using available dependencies and a clean wheel install. Full dependency resolution from public indexes was outside the checks.
- The active checkpoint and training data were deliberately excluded from the review copy. The application requires a compatible saved bundle at runtime.
- Benchmarks, released audio, and speech-quality results are pending. The current dataset and transfer summaries are separate from model quality.

## I. Git changes and integration

The checked patch contains 60 changed paths, 829 insertions, and 201 deletions compared with the source snapshot. It includes relocations, with pure moves detected as renames, and separate deletions/additions for rewritten guides. No files are staged in the review workspace.

Suggested commit message: `Restructure VITS into five project stages`

After review, create a separate review worktree from the real `vits` branch. Reproduce any relevant uncommitted source changes from the inspected baseline there before applying the patch. Run `git apply --check /mnt/newworkspace/rizoan/Vits-TTS-restructured/review/vits-restructure.patch` from that separate worktree, then apply it, review the diff, and run the CPU and packaging checks before integrating. Keep the running training workspace separate until the user approves integration.
