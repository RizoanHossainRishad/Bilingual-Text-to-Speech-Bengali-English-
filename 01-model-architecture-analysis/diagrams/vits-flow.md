# Bilingual VITS data flow

## Training

```mermaid
flowchart LR
  T["Normalized characters"] --> P["Text prior"]
  A["Training audio"] --> Q["Audio posterior"]
  Q --> F["Normalizing flow"]
  F --> M["Monotonic alignment"]
  P --> M
  M --> U["Duration targets"]
  Q --> D["Conditioned waveform decoder"]
  C["Speaker and language IDs"] --> D
  D --> W["Generated waveform"]
  W --> G["Adversarial discriminator"]
```

## Inference

```mermaid
flowchart LR
  T["Characters and language"] --> P["Text prior"]
  P --> U["Predict token durations"]
  U --> L["Expand prior to acoustic frames and sample"]
  L --> F["Inverse flow"]
  F --> D["Waveform decoder"]
  S["Speaker ID"] --> D
  D --> W["22,050 Hz WAV"]
```

The graphs highlight the main paths. See the paper for the objectives and conditioning details. [VITS paper](https://proceedings.mlr.press/v139/kim21f.html)
