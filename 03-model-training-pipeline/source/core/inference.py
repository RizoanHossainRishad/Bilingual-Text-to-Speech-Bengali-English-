"""Load one checkpoint once, validate text, and synthesize bounded chunks."""
import re
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from TTS.tts.configs.vits_config import VitsConfig
from data_pipeline.pipeline import normalize, read_json
from source.core.model import load_weights, make_model

MAX_MANUAL_FRAMES = 4096


def chunks(text, max_chars=100):
    text = normalize(text)
    if not text or max_chars < 1:
        raise ValueError('Empty text or invalid chunk size')
    # Split at sentence boundaries where possible, then at words. Do not silently truncate.
    for sentence in re.split(r'(?<=[.!?।॥])\s*', text):
        sentence = sentence.strip()
        while len(sentence) > max_chars:
            idx = sentence.rfind(' ', 0, max_chars + 1)
            if idx <= 0:
                raise ValueError('A word exceeds chunk limit; supply shorter normalized text')
            yield sentence[:idx]
            sentence = sentence[idx:].strip()
        if sentence:
            yield sentence


class YourTTSInference:
    def __init__(self, run_dir, checkpoint='best_model.pth', device=None, trust_checkpoint=False):
        run = Path(run_dir)
        config = VitsConfig()
        config.load_json(str(run / 'config.json'))
        self.speakers = read_json(run / 'speaker_map.json')
        self.languages = read_json(run / 'language_map.json')
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.vectors = read_json(run / "speaker_vectors.json")
        config.model_args.d_vector_file = None
        self.model = make_model(config, self.speakers, self.languages)
        if self.model.tokenizer.characters.vocab != read_json(run / 'vocabulary.json'):
            raise ValueError('Saved vocabulary differs from reconstructed tokenizer')
        checkpoint_path = run / checkpoint
        payload = load_weights(checkpoint_path, trust_checkpoint)
        self.model.load_state_dict(payload['model'], strict=True)
        progress = {key: payload[key] for key in ('step', 'epoch')
                    if type(payload.get(key)) is int and payload[key] >= 0}
        del payload
        self.model.to(self.device).eval()
        self.device = next(self.model.parameters()).device
        self.checkpoint = {'filename': checkpoint_path.name, 'device': str(self.device), **progress}
        self.rate = config.audio.sample_rate
        self.vocab = set(self.model.tokenizer.characters.vocab)
        self._synthesis_lock = Lock()

    @contextmanager
    def _inference_settings(self, overrides, seed):
        saved = {name: getattr(self.model, name) for name in overrides}
        if seed is not None and self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Seeded synthesis requires a CPU or CUDA device')
        cuda_devices = [self.device] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=cuda_devices, enabled=seed is not None):
            try:
                for name, value in overrides.items():
                    setattr(self.model, name, value)
                if seed is not None:
                    torch.random.default_generator.manual_seed(seed)
                    if cuda_devices:
                        with torch.cuda.device(self.device):
                            torch.cuda.manual_seed(seed)
                yield
            finally:
                for name, value in saved.items():
                    setattr(self.model, name, value)

    @torch.inference_mode()
    def synthesize(
        self, text, speaker, language, output, max_chars=100, gap_ms=120, *,
        length_scale=None, inference_noise_scale=None, inference_noise_scale_dp=None,
        max_inference_len=None, seed=None, durations=None,
        d_vector=None, record_model_inference: Callable[[float], None] | None = None,
    ):
        """Apply inference overrides for one WAV. A frame limit of zero removes the checkpoint cap."""
        if language not in self.languages:
            raise ValueError('Unknown language')
        if d_vector is None:
            if speaker not in self.speakers:
                raise ValueError('Unknown speaker')
            vector = torch.tensor(self.vectors[speaker], device=self.device)
        else:
            if speaker is not None:
                raise ValueError('Choose either a saved speaker or a reference vector')
            vector = torch.as_tensor(d_vector, dtype=torch.float32)
            expected = self.model.embedded_speaker_dim
            if vector.shape != (expected,) or not torch.isfinite(vector).all() or not vector.any():
                raise ValueError(f'Reference audio must produce a usable {expected}-value speaker vector')
            vector = vector.to(self.device)
        if len(text) > 20000 or not 0 <= gap_ms <= 2000 or not 1 <= max_chars <= 160:
            raise ValueError('Request exceeds synthesis limits')
        text = normalize(text)
        if not text:
            raise ValueError('Text is empty after normalization')
        if unknown := set(text) - self.vocab:
            raise ValueError(f'Unsupported characters: {sorted(unknown)!r}')
        token_chunks = [
            self.model.tokenizer.text_to_ids(chunk, language=language)
            for chunk in chunks(text, max_chars)
        ]
        aux = {
            'speaker_ids': None,
            'language_ids': torch.tensor([self.languages[language]], device=self.device),
            'd_vectors': vector.view(1, -1),
            'durations': None,
        }
        if durations is not None:
            if len(token_chunks) != 1:
                raise ValueError('Manual durations require text that fits in one chunk')
            token_count = len(token_chunks[0])
            if len(durations) != token_count:
                raise ValueError(f'Enter {token_count} manual durations, one per token including blanks')
            if (any(type(frames) is not int or frames < 0 for frames in durations)
                    or not 0 < sum(durations) <= MAX_MANUAL_FRAMES):
                raise ValueError(f'Manual durations must total 1 to {MAX_MANUAL_FRAMES} nonnegative whole frames')
            aux['durations'] = torch.tensor([durations], device=self.device)
        overrides = {
            name: value for name, value in {
                'length_scale': length_scale,
                'inference_noise_scale': inference_noise_scale,
                'inference_noise_scale_dp': inference_noise_scale_dp,
                'max_inference_len': max_inference_len,
            }.items() if value is not None
        }
        if max_inference_len == 0:
            overrides['max_inference_len'] = None
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp.wav')
        # Stream chunks to disk, avoiding a growing in-memory waveform.
        with self._synthesis_lock, self._inference_settings(overrides, seed):
            try:
                with sf.SoundFile(tmp, mode='w', samplerate=self.rate, channels=1, subtype='PCM_16') as f:
                    for i, ids in enumerate(token_chunks):
                        x = torch.tensor([ids], dtype=torch.long, device=self.device)
                        aux['x_lengths'] = torch.tensor([len(ids)], device=self.device)
                        samples = self._infer_chunk(x, aux, record_model_inference)
                        wav = samples.detach().cpu().numpy().reshape(-1)
                        if not len(wav) or not np.isfinite(wav).all():
                            raise RuntimeError('Invalid generated audio')
                        if i:
                            f.write(np.zeros(int(self.rate * gap_ms / 1000), dtype=np.float32))
                        f.write(np.clip(wav, -1, 1))
                tmp.replace(out)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        return out

    def _infer_chunk(self, x, aux, record_model_inference):
        if record_model_inference is None:
            return self.model.inference(x, aux_input=aux)['model_outputs']
        stream = torch.cuda.current_stream(self.device) if self.device.type == 'cuda' else None
        if stream is not None:
            stream.synchronize()
        started = perf_counter()
        outputs = self.model.inference(x, aux_input=aux)
        if stream is not None:
            stream.synchronize()
        record_model_inference(perf_counter() - started)
        return outputs['model_outputs']
