# Data preparation

The training manifest records each clip's transcript, language, speaker, split, audio hash, and relative WAV path. Keep `manifest.json` and the `wav/` tree together when copying prepared data between machines.

```text
data/prepared/
├── manifest.json
└── wav/
    ├── bn/
    └── en/
```

## Choose a data source

| Input | Setup |
| --- | --- |
| Existing prepared dataset | Copy it into `data/prepared/` or set `YOURTTS_DATA_ROOT` to its directory. |
| Private Hugging Face datasets | Use an empty or absent `data/prepared/` and set a read token as `HF_TOKEN` in the root `.env`. |
| Local Parquet | Use an empty output folder and set `local_dirs.bn` and `local_dirs.en` in the YAML. Each input directory needs `train-*.parquet` and `validation-*.parquet`. |

From the repository root with `yourtts` active, prepare the configured sources or audit an existing manifest:

```bash
python -m data_pipeline
```

The pipeline validates text and audio, resamples to 22,050 Hz mono, removes duplicates, and preserves or tops up validation splits for seen speakers. Source revisions and relative paths are defined by the [training config](../03-model-training-pipeline/source/config/config.yml).

| Language | Train | Validation | Speakers | Hours |
| --- | ---: | ---: | ---: | ---: |
| Bengali | 45,966 | 939 | 15 | 43.49 |
| English | 27,891 | 546 | 180 | 25.00 |
| Total | 73,857 | 1,485 | 195 | 68.49 |

## Speaker vectors

Run-spec generation computes a 512-value voice vector for each selected clip. The speaker encoder resamples internally to 16 kHz. Training still uses the prepared 22,050 Hz WAVs. The finished cache appears at `assets/models/vectors-<hash>.pth`. Its identity uses clip keys, audio hashes, speaker names, and encoder assets.

The local extractor defaults to CPU. The [training commands](../03-model-training-pipeline/run_commands.md#full-run-on-one-or-two-gpus) show how to use one GPU for extraction and one or two GPUs for training. A full cache is written after extraction completes. Keep it with the prepared dataset when transferring a run that you intend to resume.
