# YourTTS model architecture

This project uses Coqui VITS to generate speech in Bengali and English. The transcript supplies the words, the language ID supplies language context, and a vector derived from a recording supplies the voice characteristics.

![YourTTS training and inference pipeline. Prepared WAVs and transcripts become tokens, acoustic features and speaker vectors. Training saves a run bundle that the CLI and app use to generate WAVs.](diagrams/pipeline.png)

## Study path

| Stage | What to learn | Material |
| --- | --- | --- |
| 1. Follow one clip | Trace a WAV and its transcript through preparation, training, and playback | [Study guide](STUDY_GUIDE.md#1-follow-one-training-example) |
| 2. Open the model | Understand alignment, duration prediction, latent representations, the flow, and waveform decoding | [Model walkthrough](STUDY_GUIDE.md#2-open-the-model) |
| 3. Read the research | Study YourTTS alongside VITS and the authors' erratum | [Paper guide](PAPER_GUIDE.md) · [YourTTS PDF](papers/yourtts-icml-2022.pdf) |
| 4. Compare checkpoints | Measure English intelligibility and test Bengali speaking pace | [Hands-on study](STUDY_GUIDE.md#4-measure-quality) |

## Trace the implementation

| Step | Where to look |
| --- | --- |
| Prepare clips | [Data pipeline](../02-data-preparation-pipeline/data_pipeline/pipeline.py) preserves splits and voice identities. |
| Describe each voice | [Vector extraction](../02-data-preparation-pipeline/data_pipeline/vectors.py) produces a 512-value d-vector for each selected clip. |
| Train | [Configuration](../03-model-training-pipeline/source/config/config.yml) sets model and audio parameters. The [training worker](../03-model-training-pipeline/source/core/train_yourtts.py) builds the model from the run spec. |
| Save and continue | [Training session](../03-model-training-pipeline/source/core/training_session.py) manages fixed-step epochs, periodic checkpoints, and state restoration. |
| Generate speech | The [inference engine](../03-model-training-pipeline/source/core/inference.py) loads the run's saved vocabulary and voice vectors. |

See the [training commands](../03-model-training-pipeline/run_commands.md) to reproduce the pipeline and the [evaluation plan](../04-model-optimization/README.md) to compare generated speech.
