# Bilingual inference benchmark protocol

Run each comparison against the same completed checkpoint. Keep the model settings, device, threads, prompt order, speaker and language IDs, chunk size, and pauses fixed. Record sampling settings and seeds because VITS can generate different durations on repeat requests.

| Measurement | How to compare |
| --- | --- |
| Cold start | Measure process startup and model loading separately from the first synthesis request. |
| Warm request latency | Exclude a fixed warmup. Report request count, median, and P95 for the same prompt buckets. |
| Real-time factor | Divide synthesis time by the duration of the generated audio. A 0.8-second synthesis of a four-second clip has an RTF of 0.20. |
| CPU RAM and GPU memory | Record peak usage using the same counters and sampling boundaries for each run. Synchronize GPU work at timing boundaries for model-only timings. |
| Storage | Compare the exported inference artifacts and their required metadata. |
| Throughput | Report audio duration or successful requests per second at a stated concurrency. Record failures and HTTP 503 responses because the current app allows one synthesis at a time. |
| Speech quality | Prefer held-out Bengali and English prompts with short and long text. Report CER/WER using a fixed transcription and normalization procedure, and compare speaker similarity and listening scores where possible. |

Measure model-only inference separately from the API path, which includes normalization, chunking, and WAV writing. For a pruning trial that only applies a mask, record both sparsity and the actual dense or sparse execution format. For calibration-based quantization, use bilingual calibration prompts separate from the held-out evaluation prompts.

```text
[Same prompt and speaker] → [Baseline WAV]
                           → [Candidate WAV] → [Paired quality review]
```

Before running variants, record what size or latency improvement would justify a change and what quality loss would reject it. Use the [results record](../results/README.md) for each decision.
