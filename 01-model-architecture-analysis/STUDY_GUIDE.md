# YourTTS study guide

## 1. Follow one training example

Imagine a training clip with the English transcript `Hello!`, language `en`, and a speaker called `reader_a`. The prepared manifest connects that recording to its text, split, speaker name and unique clip ID. The example identifiers are illustrative.

| Input | What the pipeline does with it |
| --- | --- |
| `Hello!` | Normalizes Unicode and whitespace, looks up token IDs, and intersperses blank tokens for the model. |
| `en` | Maps the language to ID 1. The model learns a four-value embedding for that ID. Bengali uses ID 0. |
| `hello.wav` | Reads the 22,050 Hz waveform and computes time–frequency features. Ground-truth audio guides alignment and training losses. |
| Clip ID | Looks up the 512-dimensional d-vector extracted from that recording by the frozen speaker encoder. The vector tells the model about the voice. |
| Speaker name | Preserves speaker identity for dataset checks and inference. The saved run includes one reference vector per training speaker. |

A **grapheme tokenizer** here uses a shared character vocabulary for both languages. Bengali letters and combining marks can contribute separate IDs. The bilingual data audit checked 210 vocabulary entries, including special tokens. The same vocabulary and ID mappings travel with the checkpoint.

With a hop of 256 samples at 22,050 samples per second, neighboring acoustic frames are about 11.6 ms apart. An FFT breaks a short audio window into frequency components. The configured FFT uses 1,024 points and the mel representation uses 80 bands. A mel spectrogram is a frequency summary used in the reconstruction loss. The posterior encoder receives the linear spectrogram.

[Data preparation](../02-data-preparation-pipeline/README.md) · [Configuration](../03-model-training-pipeline/source/config/config.yml) · [Training worker](../03-model-training-pipeline/source/core/train_yourtts.py)

## 2. Open the model

### Training

```mermaid
flowchart TD
    T["Text tokens and language ID"] --> P["Text encoder builds a prior by token"]
    W["Ground-truth WAV"] --> S["Linear spectrogram"]
    S --> Q["Posterior encoder produces acoustic latents"]
    W --> G["Frozen speaker encoder produces cached d-vector"]
    Q --> F["Forward flow"]
    G -. "voice conditioning" .-> Q
    G -. "voice conditioning" .-> F
    P --> A["Monotonic alignment search"]
    F --> A
    A --> D["Duration predictor training target"]
    Q --> H["Waveform decoder"]
    G -. "voice conditioning" .-> H
    H --> L["Reconstruction and adversarial losses"]
    W --> L
```

The **posterior encoder** compresses training audio into a latent representation, a learned sequence of features. The **text encoder** predicts a distribution for each text token. The **normalizing flow** reversibly maps between acoustic and text-aligned latent spaces. **Monotonic alignment search** uses the text prior and the transformed audio representation to assign audio frames to successive tokens in order. Those assignments teach the duration predictor how long each token should last. The waveform decoder learns to turn the acoustic latent into speech. [YourTTS Figure 1 and Section 2](papers/yourtts-icml-2022.pdf) · [VITS paper](https://proceedings.mlr.press/v139/kim21f.html)

| Training signal | What it rewards |
| --- | --- |
| Mel reconstruction | Generated speech has a similar time–frequency pattern to the reference. |
| KL term | The transformed acoustic latent fits the text-conditioned distribution. |
| Duration loss | Predicted timing agrees with the training alignment. |
| Generator adversarial loss | The generated waveform resembles real speech closely enough to fool the discriminator. |
| Feature matching | Representations inside the discriminator are similar for generated and reference audio. |
| Discriminator loss | The discriminator distinguishes real and generated waveform segments. |

The repository selects `best_model.pth` by held-out mel loss. Regular `checkpoint_<step>.pth` files carry the additional state needed to continue training. To assess speech quality, listen and measure intelligibility and voice similarity on held-out text. [Checkpoint logic](../03-model-training-pipeline/source/core/train_yourtts.py) · [Resume logic](../03-model-training-pipeline/source/core/training_session.py)

### Inference

```mermaid
flowchart LR
    T["Text tokens and language ID"] --> P["Text encoder"]
    P --> R["Duration predictor"]
    G["Saved speaker d-vector"] -. "voice conditioning" .-> R
    R --> E["Expand the text prior by duration and sample"]
    P --> E
    E --> F["Reverse flow"]
    G -. "voice conditioning" .-> F
    F --> D["Waveform decoder"]
    G -. "voice conditioning" .-> D
    D --> W["22,050 Hz mono WAV"]
```

Synthesis predicts durations from text and conditioning, then repeats each token's distribution over its assigned frames. The model samples the frame-level latent, applies the reverse flow, and decodes it directly to waveform samples. The app loads a saved vector for the selected speaker. [Inference implementation](../03-model-training-pipeline/source/core/inference.py)

## 3. Make sense of model and run settings

| Setting or artifact | Meaning for this project |
| --- | --- |
| `num_layers_text_encoder: 10` | Sets the depth of the text encoder. |
| `resblock_type_decoder: '2'` | Selects the residual block design inside the waveform decoder. |
| `d_vector_dim: 512` | Matches the frozen speaker encoder. A different vector size requires matching model weights. |
| `embedded_language_dim: 4` | Sets the size of each learned language embedding. |
| `init_mode: scratch` | Initializes model weights and starts a new optimizer state. |
| `init_mode: transfer` | Copies compatible text-encoder blocks from the official 16 kHz model into the 22,050 Hz bilingual model. Vocabulary, language and acoustic layers initialize for the local run. |
| `init_mode: resume` | Restores a compatible local run, including weights, optimizer state and progress. |
| `config.json`, `vocabulary.json`, ID maps, `speaker_vectors.json` | Keep these files with the selected weights when moving a synthesis run. |
| `length_scale` | Scales predicted durations per request. Larger values usually produce slower speech. |
| `inference_noise_scale_dp`, `inference_noise_scale` | Control duration variation and acoustic latent variation respectively. |
| `seed`, `max_chars`, `gap_ms`, `max_inference_len`, `durations` | Control repeatability, chunk boundaries, inserted silence, frame cap and optional manual timing. |

[Authoritative YAML](../03-model-training-pipeline/source/config/config.yml) · [Transfer implementation](../03-model-training-pipeline/source/core/transfer.py) · [Inference controls](../05-yourtts-tts-app/README.md)

## 4. Measure quality

### Exercise A — Diagnose fast Bengali speech

1. Pick a trained checkpoint, one Bengali speaker and a short prompt. Keep the text, speaker, checkpoint, seed and device fixed.
2. Synthesize the same prompt at `length_scale=1.0` and `length_scale=1.2`. Use the same chunk and pause settings. Compare WAV duration, clarity and repeated syllables.
3. If pace improves but the repeats persist, compare checkpoints at the same settings and inspect an available alignment plot in TensorBoard. Look for skipped tokens or stretches that stay on one token for too long. Repeated syllables can also come from segmentation or training data.

### Exercise B — Measure English intelligibility

Build a fixed set of held-out sentences and cover several speakers, punctuation patterns and sentence lengths. Decode each generated WAV with the same English automatic speech recognition (ASR) model. Apply the same normalization to reference and ASR text and compute WER and CER for each candidate checkpoint. Listen to a sample of ASR errors and benchmark the ASR system on real validation recordings to understand its own errors.

| Measure | How to interpret it |
| --- | --- |
| WER | Word substitutions, deletions and insertions divided by the number of reference words. Lower is better. |
| CER | The same calculation at character level. Document how Unicode and spacing are normalized. |
| MOS and similarity MOS | Mean opinion scores average listener ratings. Rate naturalness and likeness to a speaker reference separately. |
| Speaker similarity | Compare embeddings from a documented independent speaker encoder using cosine similarity. |
| Real-time factor | Divide synthesis time by audio duration. Record the device, checkpoint and prompt length. |

For example, reference `the cat sat` and ASR output `the cat` give one deletion over three reference words, or 33.3% WER. Report scores by language to see each language's progress. The CPU smoke run verifies execution and audio output. The full quality evaluation is pending. [Local verification results](../ENGINEERING_REPORT.md)

## Check your understanding

1. **Which input controls the voice?** The saved speaker d-vector supplies the voice reference. The text supplies the words and the language ID supplies language context.
2. **How does inference decide how many acoustic frames to generate?** The duration predictor assigns frames to tokens, and the inference engine expands the text prior to that length before decoding.
3. **Which file should you choose to continue training?** Use a valid numbered regular checkpoint for optimizer, scheduler and progress state. Choose `best_model.pth` to synthesize from the lowest held-out mel-loss model.
