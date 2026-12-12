# Research papers and reading notes

## Start with YourTTS

Casanova, E., Weber, J., Shulby, C. D., Candido Junior, A., Gölge, E., and Ponti, M. A. (2022). *YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for Everyone*. ICML, PMLR 162, pp. 2709–2720. [Publisher page](https://proceedings.mlr.press/v162/casanova22a.html) · [Local PDF](papers/yourtts-icml-2022.pdf) · [Publisher PDF](https://proceedings.mlr.press/v162/casanova22a/casanova22a.pdf)

| Read | What to look for |
| --- | --- |
| Section 2 and Figure 1 | Follow how the language embedding and external speaker vector enter the model. Trace the training and inference paths separately. |
| Section 3 | Record the training languages, datasets and speaker encoder. Check whether each experiment used speakers seen during training. |
| Section 4 | Compare naturalness and similarity results. Check which reference audio, language and speaker groups each table describes. |
| Sections 5–7 | Distinguish conversion of existing audio, adaptation that updates weights, and synthesis for a speaker unseen during training. Read the reported limitations before applying the results to Bengali. |

Read the authors' erratum alongside the experiment tables. The four published `+ SCL` fine-tuning experiments had a gradient propagation bug, so the labeled runs continued training without that loss affecting weight updates. This repository uses external speaker vectors and leaves the optional speaker-consistency loss disabled. [Authors' erratum](https://github.com/Edresson/YourTTS#erratum) · [Updated arXiv record](https://arxiv.org/abs/2112.02418)

## Read the supporting work

| Paper | What it explains in this project |
| --- | --- |
| **VITS**, Kim, Kong, and Son, ICML 2021. [Publisher page](https://proceedings.mlr.press/v139/kim21f.html) · [PDF](https://proceedings.mlr.press/v139/kim21f/kim21f.pdf) | The end-to-end backbone. Focus on the conditional variational autoencoder, monotonic alignment search, stochastic duration predictor and adversarial waveform training. |
| **HiFi-GAN**, Kong, Kim, and Bae, NeurIPS 2020. [Publisher page](https://proceedings.neurips.cc/paper/2020/hash/c5d736809766d46260d816d8dbc9eb44-Abstract.html) | The generator and discriminator design behind the waveform decoder. The YourTTS paper describes how its decoder uses learned latents. |
| **Coqui VITS model documentation**. [Model reference](https://docs.coqui.ai/en/latest/models/vits.html) | Maps the research terms to configuration fields, speaker management and the Vits interface. Use the repository's code and pinned dependencies for exact runtime behavior. |

## Compare the published work with the review pipeline

| Area | Published work or release | Bengali–English implementation |
| --- | --- | --- |
| Languages | The paper reports English, Portuguese and French experiments | `bn` and `en` with distinct language IDs |
| Audio | The official checkpoint uses 16 kHz synthesis | 22,050 Hz synthesis. The separate speaker encoder processes 16 kHz audio internally |
| Voice selection | Research experiments include unseen-speaker synthesis and voice conversion | The CLI and app consume reference vectors saved for known speakers |
| Initialization | The paper uses several training and transfer schedules | Scratch, text-encoder transfer, and full-state resume. Official-weight transfer matched 180 text-encoder block tensors in the review test |
| Reported results | The paper measures naturalness and voice similarity on its own data | CPU smoke validates execution and WAV output. Bengali and English quality scores are pending |

[YourTTS paper](https://proceedings.mlr.press/v162/casanova22a.html) · [Official model release](https://github.com/coqui-ai/TTS/releases/tag/v0.10.1_models) · [Local validation report](../ENGINEERING_REPORT.md)

## PDF attribution

The bundled PDF is the original PMLR publication by Casanova et al. (2022), reproduced without changes under PMLR's CC BY 4.0 publication terms. [Original publication](https://proceedings.mlr.press/v162/casanova22a.html) · [PMLR publication agreement](https://proceedings.mlr.press/pmlr-license-agreement.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
