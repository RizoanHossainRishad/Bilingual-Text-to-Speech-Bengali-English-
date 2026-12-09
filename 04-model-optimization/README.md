# Model optimization

This stage is for making VITS inference smaller or faster while preserving Bengali and English pronunciation, speaker identity, and speech quality. Pruning and quantization are the first experiment tracks. Benchmark and quality results are pending.

```text
[Save baseline] → [Profile] → [Prune or quantize one component]
                                     ↓
                      [Measure speed, size, and quality]
                                     ↓
                              [Keep or reject]
```

| Track | What changes | Start here |
| --- | --- | --- |
| Pruning | Zero selected weights or remove groups of weights such as channels. | [Pruning experiment](experiments/pruning.md) |
| Quantization | Represent selected weights or activations with lower precision. | [Quantization experiment](experiments/quantization.md) |
| Precision, compilation, or export | Try FP16/BF16, graph compilation, or an export backend as separate comparisons if profiling supports them. | [Benchmark protocol](benchmarks/README.md) |

## Experiment order

1. Establish a dense floating-point baseline using a completed checkpoint, its metadata, and the existing inference engine.
2. Profile model loading, the text encoder, duration prediction, inverse flow, waveform decoding, and the API/WAV path. Choose a component based on elapsed time, memory, or artifact size.
3. Evaluate pruning and quantization separately against the same baseline. Verify that each variant loads and produces valid audio before measuring speed or quality.
4. Collect per-language results on the same held-out prompts, speakers, and output settings. Apply acceptance criteria before combining techniques.
5. Save optimized variants as separate inference artifacts with a loader that matches their representation. Keep original training checkpoints available for resume.

The [benchmark protocol](benchmarks/README.md) fixes the comparison conditions. [Results](results/README.md) describes what evidence to publish.
