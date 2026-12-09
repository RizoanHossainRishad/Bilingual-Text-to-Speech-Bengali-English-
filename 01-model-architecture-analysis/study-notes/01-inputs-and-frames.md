# Lesson 1 · Characters, samples, and frames

A waveform is a sequence of sample values. A spectrogram groups nearby samples into frames and describes the frequency content of each frame. VITS learns to connect the time axis of those frames with the sequence of symbols in the transcript.

```text
[Transcript] → [Normalize] → [Token IDs]
                                  ↓
[Recorded WAV] → [Spectrogram] → [Align tokens with frames]
```

| Idea | What it means in this repository |
| --- | --- |
| Sample rate | The pipeline prepares mono WAV at 22,050 samples per second. The inference engine writes WAV at the rate recorded in the model config. |
| Analysis window | The FFT and window lengths are both 1,024 samples. One window covers about 46.4 ms of audio. |
| Hop length | Windows advance 256 samples at a time, about 11.6 ms. This is roughly 86 frame steps per second. The exact frame count also depends on windowing and padding. |
| Mel spectrum | The model config uses 80 mel bins. A mel spectrogram summarizes frequencies on a perceptual scale. The VITS paper uses a linear-scale spectrogram for the audio posterior and a mel reconstruction loss. [Paper §§2.1.2 and 3.2](https://arxiv.org/html/2106.06103) |
| Character tokenizer | This project uses a shared Bengali–English character inventory with blank insertion. The original VITS paper describes phoneme input. [Paper §3.2](https://arxiv.org/html/2106.06103) |

## Work it through

Suppose the training text is `hello`. As a simplified blank-insertion example, five letters produce eleven positions:

```text
_ h _ e _ l _ l _ o _
```

Here `_` represents a special blank token. The project checks that the token sequence can fit into the available acoustic frames. Otherwise, even a monotonic path that gives every token one frame would be impossible. A rough first check divides the number of samples by 256. The dataset pipeline makes this check during preparation, and the trainer checks the actual token sequence again. [Data pipeline](../../02-data-preparation-pipeline/data_pipeline/pipeline.py) · [Training code](../../03-model-training-pipeline/source/core/train_vits.py)

1. About how long is a hop in milliseconds, and how many hops fit in two seconds?
2. Why can adding blank tokens make alignment harder for a very short clip?
3. If the languages share a vocabulary, where does the model get its language choice?

<details>
<summary>Check your understanding</summary>

1. A hop of 256 at 22,050 Hz is about 11.6 ms. A two-second clip has roughly 172 hop intervals.
2. Blanks add positions to the sequence, so they affect the minimum number of acoustic frames needed for alignment.
3. The two languages share a character inventory. The language ID is a separate model input.

</details>

Continue to [Lesson 2](02-training-and-inference.md) to see how VITS learns timing.
