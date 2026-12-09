# VITS quantization experiment

Quantization stores or computes selected tensors with lower numerical precision. It can reduce weight storage and memory traffic when the device and runtime support the chosen format.

```text
[Float weights] → [Choose scale and round] → [Packed lower-precision weights]
                                                  ↓
                                    [Compatible inference kernel]
```

For a simplified symmetric example, a scale of `0.05` maps a weight of `0.42` to the integer `8`. Reconstructing it gives `0.40`. The difference is the quantization error. Different tensor groups can use different scales.

| Method | What changes | Role in this project |
| --- | --- | --- |
| Weight-only | Lower-precision weights with floating-point activations. | Profile eligible linear operators first and test a supported representation on the intended device. |
| Dynamic or static activation quantization | Quantize activations at runtime or use ranges estimated from calibration. | Test only supported operator paths. Use a separate bilingual calibration set when calibration is required. |
| Quantization-aware training | Simulate quantization during fine-tuning, then convert the resulting model. | Evaluate later if a post-training variant misses the quality target and a supported fine-tuning path is available. |

Operator coverage and kernel availability depend on the PyTorch build, backend, dtype, and hardware. Check the repository's pinned dependencies against the chosen quantization backend before implementing a variant. [torchao inference workflows](https://docs.pytorch.org/ao/stable/workflows/inference.html) · [Quantization-aware training](https://docs.pytorch.org/ao/stable/workflows/qat.html)

## First experiment

1. Record a floating-point CPU or GPU baseline and profile the eligible operators. Start with one supported layer group, such as text-encoder linear projections if the profile identifies a useful target.
2. Keep the waveform decoder, duration predictor, and flow in their baseline precision for the first comparison. Measure how much of the model the variant actually converts.
3. Reuse the same prompts, speaker IDs, language IDs, and sampling settings. Evaluate both languages, including long inputs and inputs with varied timing or punctuation.
4. Confirm the packed artifact reloads through a compatible inference path. Track kernel selection, memory, file size, and end-to-end latency. Conversion overhead and floating-point fallbacks can dominate the result.
5. Expand to further operator groups only when a measured bottleneck and the available kernel support justify it.

Keep the original checkpoint and store quantized outputs as separate inference variants. The existing FastAPI workload can be used for end-to-end comparisons after finding a compatible loader. [App contract](../../05-vits-tts-app/README.md) · [Benchmark protocol](../benchmarks/README.md)
