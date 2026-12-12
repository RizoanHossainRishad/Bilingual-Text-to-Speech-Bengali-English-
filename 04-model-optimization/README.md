# Model evaluation and optimization

Start with a trained checkpoint and a held-out prompt set for Bengali and English. Fix the checkpoint, device, voice references, text, seed, and inference parameters before comparing changes.

```text
[Baseline checkpoint] → [Generate the same test prompts] → [Measure] → [Compare]
         ↑                                                               ↑
         └──── exact settings, saved prompts, and per-language results ───┘
```

| Metric | What it covers |
| --- | --- |
| Word error rate and character error rate | Intelligibility against the same reference text. Report each language separately. |
| Blind listening and speaker similarity | Naturalness, clarity, pacing, and voice resemblance. |
| Median and p95 latency, real-time factor, and peak memory | Inference speed and resource use. Real-time factor is synthesis time divided by generated audio duration. |

| Experiment | What to verify |
| --- | --- |
| Structured pruning | Measure size and latency after removing selected weights or channels. Check intelligibility after recovery training. |
| Quantization | Begin with supported CPU layers. Check WAV output and quality for the same inputs. |
| Export | Compare the original and exported model with matching inputs, voice vectors, and seeds. |

Use a portable identifier such as `checkpoint_190000.pth` and record the hardware and software versions in each benchmark. Keep private prompts, WAVs, and model artifacts in local storage. Benchmark results are pending. [Speech app](../05-yourtts-tts-app/README.md) · [Quality study guide](../01-model-architecture-analysis/STUDY_GUIDE.md#4-measure-quality)
