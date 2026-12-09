# Optimization results records

This directory holds reproducible reports from completed pruning, quantization, or other inference experiments. The first measurements are pending.

| Record | Include |
| --- | --- |
| Baseline | Checkpoint identifier, framework version, device, and artifact size. |
| Candidate | Changed layers, pruning rate or quantization format, runtime and hardware support, and the corresponding inference loader. |
| Performance | Cold start, warm median and P95 latency, real-time factor, peak memory, and throughput if measured. |
| Speech quality | Separate Bengali and English pronunciation measures, speaker similarity or listener scores when available, and examples of any regressions. |
| Decision | Whether the candidate met the predefined thresholds, with the benchmark configuration and command used. |

Use only publication-approved audio examples. Local optimized checkpoints and private prompts should stay outside Git.
