# Assets

Keep shareable figures and approved sample audio here. Store the pretrained speaker encoder and the generated d-vector cache in the Git-ignored `assets/models/` directory.

| Local file | Purpose |
| --- | --- |
| `models/model_se.pth.tar` and `models/config_se.json` | Pinned speaker encoder weights and configuration. |
| `models/vectors-<hash>.pth` | The finished 512-value vector cache for the selected clips. |

For training resume on another computer, copy the matching `models/` files alongside the prepared data and the complete run directory. Set `YOURTTS_ASSET_ROOT` if you store the cache somewhere else. A trained run carries its own speaker vectors for inference. [Data preparation](../02-data-preparation-pipeline/README.md) · [Training commands](../03-model-training-pipeline/run_commands.md)
