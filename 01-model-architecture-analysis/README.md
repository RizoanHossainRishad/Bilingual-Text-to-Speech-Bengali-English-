# Study VITS from text to waveform

VITS learns to turn text into a waveform in one jointly trained model. This study path starts with the inputs and works through alignment, generation, bilingual transfer, and the evidence in the paper. Each lesson ends with a way to check your understanding.

```text
[1 · Read the inputs] → [2 · Follow training and inference]
      → [3 · Trace the bilingual checkpoint] → [4 · Read the paper's evidence]
```

| Lesson | What you should be able to explain |
| --- | --- |
| [1 · Characters, samples, and frames](study-notes/01-inputs-and-frames.md) | Why a text sequence and an audio sequence have different lengths and how VITS represents each. |
| [2 · How VITS learns and speaks](study-notes/02-training-and-inference.md) | What the text prior, audio posterior, flow, alignment, duration predictor, and decoder do. |
| [3 · Bilingual conditioning and transfer](study-notes/bilingual-transfer.md) | Why the model can reuse acoustic weights and why the vocabulary and ID maps travel with a checkpoint. |
| [4 · Paper reading workbook](study-notes/04-paper-workbook.md) | How to use the figures, losses, ablations, and listening tests to reason about this project. |

Use the [training and inference diagrams](diagrams/vits-flow.md) as a reference while reading. The [paper index](papers/README.md) links the original PDF, supplementary material, and implementations.

When comparing VITS with work on the StyleTTS2 or YourTTS branches, record the architecture, datasets, and evaluation conditions. Keep measured outcomes with the evaluation artifacts and identify the checkpoint used.
