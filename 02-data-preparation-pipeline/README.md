# Data preparation pipeline

Turn the private Bengali and English source splits into 22,050 Hz mono PCM WAV files, an audited character inventory, and a reproducible training manifest.

![Implemented data preparation steps](diagrams/data-pipeline.svg)

## Sources and schema

The pipeline streams the private Hub datasets at a resolved revision, or reads local Parquet files named `train-*.parquet` and `validation-*.parquet` for each language. Local source shards are fingerprinted by SHA-256. [Bengali source](https://huggingface.co/datasets/RizitoREE/bengali-tts) · [English source](https://huggingface.co/datasets/RizitoREE/english-tts)

| Field | Required content |
| --- | --- |
| `audio` | Embedded WAV bytes. The pipeline decodes them with SoundFile. |
| `normalized_text` | Text supplied by the source. The pipeline applies NFC and collapses whitespace. |
| `speaker_id` | Integer speaker identifier from the source. |
| `source_dataset` | Non-empty corpus name. Together with language and speaker ID it identifies a speaker. |

The recorded dataset audit reports:

| Metric | Bengali | English | Total |
| --- | ---: | ---: | ---: |
| Source rows | 47,018 | 28,561 | 75,579 |
| Train | 45,966 | 27,891 | 73,857 |
| Validation | 939 | 546 | 1,485 |
| Usable | 46,905 | 28,437 | 75,342 |
| Hours | 43.49 | 25.00 | 68.49 |
| Training speakers | 15 | 180 | 195 |

## Run and validate

Install the [training environment](../03-model-training-pipeline/README.md#environment-setup) from the repository root. Edit `source/config/train.yml` inside stage 3 or pass an override file to the CLI. Relative dataset and shard paths resolve from stage 3.

For private Hub access, add a read token to `~/.config/vits/.env` as `HF_TOKEN`, use `VITS_ENV_FILE` to select another file, or supply `HF_TOKEN` in the process environment. The Kaggle notebook uses Kaggle Secrets. A complete local Parquet configuration needs no Hub authentication.

```bash
python -m data_pipeline
```

The pipeline validates mono WAV format, duration, finite and non-silent audio, and enough acoustic frames for text alignment. It resamples, hashes normalized PCM to remove duplicates across both languages and splits, then preserves seen-speaker validation and deterministically tops it up toward 2% per speaker using seed 42. It holds out validation clips whose speaker has no training clip.

| Output | What to review |
| --- | --- |
| `wav/`, `manifest.json` | Relative WAV paths, row IDs, normalized text, speaker and language IDs, split, frames, audio hashes, source revisions, and processing policy. |
| `data_report.json`, `rejected.json` | Counts, duration, speakers, split ratios, and rejection reasons. |
| `unseen_speaker_holdout.json` | Validation-only speaker rows held out from training and validation. |
| `characters_raw.json`, `characters_normalized.json` | Character counts and whether each character belongs to the base inventory. |

To train on an already prepared dataset, set `data_root` to its existing directory and proceed to the training spec after reviewing the reports. The data-preparation command reuses an intact cache when provenance, rate, pipeline version, and split policy match. Choose a fresh cache directory when those inputs change. Keep both source and generated data outside Git.
