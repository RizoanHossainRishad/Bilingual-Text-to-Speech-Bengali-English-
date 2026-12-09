# Lesson 4 · Read the VITS paper with a checklist

Open the [ICML paper](https://proceedings.mlr.press/v139/kim21f.html) and keep the [training and inference diagrams](../diagrams/vits-flow.md) next to it. Write down what a result measured before deciding how to apply it to this project.

| Reading pass | Where to look | What to write down |
| --- | --- | --- |
| 1 · Follow the signal | Figure 1 and §2.5 | Trace text, recorded audio, latent variables, and waveform output. Mark the components used only during training. |
| 2 · Follow the alignment | §§2.1–2.2 | Identify the prior and posterior, the role of the flow, and how the alignment supplies duration targets. |
| 3 · Follow the loss | §§2.3–2.4 | Match reconstruction, KL, duration, generator adversarial loss, and feature matching to their inputs. |
| 4 · Follow the evidence | §§3–4 | Identify the dataset, comparison models, listening test conditions, and what each ablation removes. |

## Practice questions

1. Why can inference generate speech with no reference recording for the sentence?
2. How would you tell whether a poor Bengali sample came from text handling, timing, or waveform generation?
3. The authors compare stochastic and deterministic duration prediction. What would you hold fixed when repeating that comparison?
4. The LJ Speech listening tests compare naturalness on that dataset. What would you collect to evaluate bilingual performance here?

<details>
<summary>Suggested answers</summary>

1. The encoder supplies a text-conditioned prior, and predicted durations expand it over acoustic frames. Sampling, inverse flow, and decoding generate the waveform.
2. Inspect normalization and token IDs first. Compare token timing or alignment next. Then listen for decoder artifacts, such as clicks or unnatural noise, using the same model inputs.
3. Hold the dataset, architecture outside of the duration predictor, evaluation texts, speakers, sampling settings, and evaluation method fixed. Record any additional changes that are necessary.
4. Use held-out Bengali and English text, a consistent set of speakers, and comparable prompt lengths. Measure pronunciation and listen for naturalness. Use a separate prompt set for code-switching if evaluating that capability.

</details>

## Paper versus this project

| Topic | Original research | This repository |
| --- | --- | --- |
| Text input | The paper describes converting text to phonemes. | A shared audited character vocabulary with separate language IDs. |
| Evaluation | The authors report listening tests, model comparisons, ablations, and synthesis speed. | Local bilingual quality and optimization results belong in stage 4 once measured. |
| Initialization | Follow the paper's setup for its reported experiments. | Select scratch, scoped acoustic transfer, or full-state resume. |

Take your notes against the [paper's experimental sections](https://arxiv.org/html/2106.06103) and the [repository training guide](../../03-model-training-pipeline/README.md).
