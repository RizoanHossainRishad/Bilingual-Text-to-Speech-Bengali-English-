# Lesson 2 · How VITS learns and speaks

Training uses paired text and real audio. Inference starts with text and the selected speaker and language. The model then predicts the timing and generates its own audio.

## The two paths

```text
[Training audio] → [Posterior latent] → [Flow] → [Prior space]
                                                        ↕ alignment and KL loss
[Training text] → [Text encoder] → [Token-wise prior]
```

```text
[Inference text] → [Text encoder + duration prediction]
    → [Expand and sample the prior] → [Inverse flow] → [Waveform decoder] → [WAV]
```

| Component | What to picture | Role |
| --- | --- | --- |
| Text prior | A distribution of possible latent values associated with each text token | Text supplies likely acoustic representations before the model sees recorded audio. |
| Audio posterior | A distribution inferred from the recorded spectrogram | Training can sample a latent representation informed by the actual speech. |
| Normalizing flow | A reversible sequence of transformations | During training it maps the sampled audio latent into the prior space. At inference the model samples in prior space and applies the inverse transformation before decoding. |
| Monotonic alignment search | A path through token positions and acoustic frames from left to right | Training assigns frames to tokens in order. Counts along the path supply duration targets. |
| Stochastic duration predictor | A model of how many frames each token can occupy | At inference it can sample different timings for the same text. |
| Waveform decoder | A network that turns a sequence of latents into audio samples | It upsamples the frame-rate latent sequence to a waveform. |
| Discriminator | A network that compares generated and recorded speech during training | Its scores and internal features shape the generator's training signal. |

The audio posterior and discriminator are used by the training path. Inspect the [VITS method and architecture](https://arxiv.org/html/2106.06103) alongside the repository's [inference engine](../../03-model-training-pipeline/source/core/inference.py).

## Why several losses are needed

| Loss | What it encourages |
| --- | --- |
| Mel reconstruction | Generated and recorded speech have similar mel-spectrogram content. |
| KL divergence | The transformed audio posterior agrees with the prior given the aligned text. |
| Duration | The predicted duration distribution fits the frame counts obtained from alignment. |
| Adversarial and feature matching | The generator learns from both discriminator decisions and intermediate discriminator features. |

These terms train different aspects of speech. A loss curve is a debugging signal. Pronunciation, speaker identity, and naturalness require their own evaluation. [Paper §§2.1–2.4](https://arxiv.org/html/2106.06103)

## Work it through

Three toy tokens `A B C` have durations `[2, 3, 2]`. Draw the seven-frame path and then trace where an eight-frame output could come from.

<details>
<summary>Answer</summary>

The seven-frame expansion is `A A B B B C C`. If the duration predictor samples one more frame for `B`, the new path is `A A B B B B C C`. This changes speaking timing while preserving token order.

</details>

## Trace an inference request

In [VitsInference](../../03-model-training-pipeline/source/core/inference.py), follow text validation, chunking, ID lookup, `model.inference`, and WAV writing in that order. Longer requests can include pauses between chunks. This matters when measuring the latency and duration of end-to-end synthesis.
