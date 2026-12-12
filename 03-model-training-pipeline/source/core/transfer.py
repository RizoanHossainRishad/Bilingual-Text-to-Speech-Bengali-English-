"""Initialize compatible text encoder layers from the official 16 kHz release."""
from pathlib import Path

import torch

from data_pipeline.vectors import checksum


def transfer_release(model, folder):
    if not folder:
        raise ValueError('Set transfer_dir to the extracted official YourTTS release')
    path = Path(folder) / 'model_file.pth'
    if checksum(path) != '017bfd8907c80bb5857d65d0223f0e4e4b9d699ef52e2a853d9cc7eb7e308cf0':
        raise ValueError('Expected the official v0.10.1_models YourTTS checkpoint')
    source = torch.load(path, map_location='cpu', weights_only=True)['model']
    target = model.state_dict()
    loaded, skipped = {}, {}
    for key, tensor in target.items():
        if not key.startswith('text_encoder.encoder.'):
            skipped[key] = 'fresh vocabulary, language IDs, duration, acoustic model or discriminator'
        elif key not in source or source[key].shape != tensor.shape:
            raise ValueError(f'Expected compatible YourTTS text encoder tensor {key}, target {tuple(tensor.shape)}')
        else:
            loaded[key] = source[key]
    if not loaded:
        raise ValueError('No text encoder blocks matched')
    target.update(loaded)
    model.load_state_dict(target, strict=True)
    return dict(loaded=sorted(loaded), skipped=skipped, unused_source=sorted(source.keys()-loaded.keys()),
                loaded_elements=sum(t.numel() for t in loaded.values()),
                total_elements=sum(t.numel() for t in target.values()))
