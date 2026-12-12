"""Compute per-utterance YourTTS speaker conditioning in a separate cache."""
import hashlib
import json
import urllib.request
from pathlib import Path

import torch
from tqdm import tqdm
from TTS.tts.utils.speakers import SpeakerManager

from source.core.training_session import atomic_write

RELEASE = 'https://github.com/coqui-ai/TTS/releases/download/speaker_encoder_model/'
ASSET_HASHES = {
    'model_se.pth.tar': '8f96efb20cbeeefd81fd8336d7f0155bf8902f82f9474e58ccb19d9e12345172',
    'config_se.json': 'fae90047dd3669412abaaee851817faed53e9cdae3f0f50f7558c8d4a61cc7b4',
}


def checksum(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encoder_assets(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in ASSET_HASHES:
        path = root / name
        if not path.is_file():
            atomic_write(path, lambda tmp: urllib.request.urlretrieve(RELEASE + path.name, tmp))
    return verify_encoder_assets(root)


def verify_encoder_assets(root):
    paths = []
    for name, expected in ASSET_HASHES.items():
        path = Path(root) / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing speaker encoder asset {name}')
        if checksum(path) != expected:
            raise ValueError(f'Speaker encoder asset failed checksum: {name}')
        paths.append(path)
    return paths


def load_speaker_encoder(paths, *, use_cuda=False):
    return SpeakerManager(
        encoder_model_path=str(paths[0]), encoder_config_path=str(paths[1]), use_cuda=use_cuda,
    )


def prepare_vectors(rows, cfg):
    paths = encoder_assets(cfg['asset_root'])
    digest = hashlib.sha256()
    for path in paths:
        digest.update(checksum(path).encode())
    for row in rows:
        record = [row[k] for k in ('audio_unique_name', 'sha256', 'speaker_name')]
        digest.update(json.dumps(record, ensure_ascii=False).encode() + b'\n')
    identity = digest.hexdigest()
    output = Path(cfg['asset_root']) / f'vectors-{identity}.pth'
    if output.exists():
        vectors = torch.load(output, map_location='cpu', weights_only=True)
    else:
        use_cuda = cfg.get('vector_device') == 'cuda'
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError('CUDA speaker-vector extraction needs a visible GPU.')
        manager = load_speaker_encoder(paths, use_cuda=use_cuda)
        vectors = {}
        with torch.inference_mode():
            for row in tqdm(rows, desc='Extracting speaker vectors', unit='clip'):
                vectors[row['audio_unique_name']] = dict(name=row['speaker_name'], embedding=manager.compute_embedding_from_clip(row['audio_file']))
    if len(vectors) != len(rows):
        raise ValueError('Duplicate or missing clip keys in d-vector cache')
    for row in rows:
        item = vectors[row['audio_unique_name']]
        vector = torch.as_tensor(item['embedding'])
        if item['name'] != row['speaker_name'] or vector.shape != (cfg['model']['d_vector_dim'],) or not torch.isfinite(vector).all() or vector.norm() == 0:
            raise ValueError(f"Invalid d-vector for {row['audio_unique_name']}")
    if not output.exists():
        atomic_write(output, lambda tmp: torch.save(vectors, tmp))
    # Hash numerical conditioning, independently of the checkpoint archive filename.
    for row in rows:
        digest.update(torch.as_tensor(vectors[row['audio_unique_name']]['embedding'], dtype=torch.float32).numpy().tobytes())
    return str(output), digest.hexdigest()
