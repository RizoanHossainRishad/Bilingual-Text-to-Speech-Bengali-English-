# Lesson 3 · Bilingual conditioning and transfer

| Decision | Effect |
| --- | --- |
| Audited character vocabulary | Bengali and English share one character tokenizer. Resume and inference verify the saved token order. |
| Speaker and language IDs | The model uses 256-dimensional speaker and 4-dimensional language embeddings. ID maps travel with the checkpoint. |
| Acoustic transfer | Map compatible pretrained tensors into the posterior encoder, flow, and waveform decoder. Preserve the saved weight-normalization mapping and require full coverage of these modules. |
| Fresh initialization for the remaining modules | The bilingual text encoder, duration predictor, embedding tables, and discriminator start from their target-model initialization. |

The actual implementation and compatibility checks live in the [training package](../../03-model-training-pipeline/README.md).

## Trace a checkpoint

```text
[Symbols] → [Saved token IDs] ─┐
[Speaker + language] → [IDs] ─┼→ [Model configuration + weights] → [WAV]
[Audio settings] ─────────────┘
```

| File | What it tells the model |
| --- | --- |
| `vocabulary.json` | Which model input index belongs to each symbol. |
| `speaker_map.json` and `language_map.json` | Which learned embedding rows to use. |
| `config.json` | How to construct the layers, tokenizer, and audio settings. |
| Checkpoint `.pth` | The trained tensors. Full checkpoints also carry the state used to resume training. |

The language embedding represents a chosen language and the speaker embedding identifies a learned voice. A model input combines both with one text chunk. The training code restores the saved maps and checks shapes, and inference rebuilds the vocabulary before strictly loading the model weights. [Shared model code](../../03-model-training-pipeline/source/core/model.py) · [Inference engine](../../03-model-training-pipeline/source/core/inference.py)

## Why transfer can be partial

The pretrained VCTK checkpoint provides working acoustic layers. The repository transfers the posterior encoder, flow, and waveform decoder, and checks names and shapes. The text encoder, duration predictor, embedding tables, and discriminator receive fresh initialization for the target model. A recorded run transferred 36.92% of all state elements while covering all elements in the intended acoustic modules. These percentages have different denominators. [Transfer implementation](../../03-model-training-pipeline/source/core/train_vits.py)

<details>
<summary>Check your understanding</summary>

- If token ID assignments change, the same input ID can refer to a different symbol. The inference vocabulary check compares the saved and reconstructed assignments.
- Increasing the language embedding size changes the model shape. It affects checkpoint compatibility even if the language names stay the same.
- Transfer starts with a selected subset of tensors. Resume reconstructs the saved training state, including the optimizers, schedulers, and progress counters.

</details>

Continue to the [paper workbook](04-paper-workbook.md) to practice comparing model claims and measured results.
