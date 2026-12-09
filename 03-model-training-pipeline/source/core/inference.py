"""Load one checkpoint once, validate text, and synthesize bounded chunks."""
import re
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from TTS.tts.configs.vits_config import VitsConfig
from data_pipeline.pipeline import normalize, read_json
from source.core.model import load_weights, make_model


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


class VitsInference:
    def __init__(self, run_dir, checkpoint='best_model.pth', device=None, trust_checkpoint=False):
        run = Path(run_dir)
        config = VitsConfig()
        config.load_json(str(run / 'config.json'))
        self.speakers = read_json(run / 'speaker_map.json')
        self.languages = read_json(run / 'language_map.json')
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = make_model(config, self.speakers, self.languages)
        if self.model.tokenizer.characters.vocab != read_json(run / 'vocabulary.json'):
            raise ValueError('Saved vocabulary differs from reconstructed tokenizer')
        state = load_weights(run / checkpoint, trust_checkpoint)['model']
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.rate = config.audio.sample_rate
        self.vocab = set(self.model.tokenizer.characters.vocab)

    @torch.inference_mode()
    def synthesize(self, text, speaker, language, output, max_chars=100, gap_ms=120):
        if speaker not in self.speakers or language not in self.languages:
            raise ValueError('Unknown speaker or language')
        if len(text) > 20000 or not 0 <= gap_ms <= 2000 or not 1 <= max_chars <= 160:
            raise ValueError('Request exceeds synthesis limits')
        text = normalize(text)
        if not text:
            raise ValueError('Text is empty after normalization')
        if unknown := set(text) - self.vocab:
            raise ValueError(f'Unsupported characters: {sorted(unknown)!r}')
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp.wav')
        # Stream chunks to disk, avoiding a growing in-memory waveform.
        try:
            with sf.SoundFile(tmp, mode='w', samplerate=self.rate, channels=1, subtype='PCM_16') as f:
                for i, chunk in enumerate(chunks(text, max_chars)):
                    ids = self.model.tokenizer.text_to_ids(chunk, language=language)
                    x = torch.tensor([ids], dtype=torch.long, device=self.device)
                    aux = {'x_lengths': torch.tensor([len(ids)], device=self.device),
                           'speaker_ids': torch.tensor([self.speakers[speaker]], device=self.device),
                           'language_ids': torch.tensor([self.languages[language]], device=self.device),
                           'd_vectors': None, 'durations': None}
                    wav = self.model.inference(x, aux_input=aux)['model_outputs'].detach().cpu().numpy().reshape(-1)
                    if not len(wav) or not np.isfinite(wav).all():
                        raise RuntimeError('Invalid generated audio')
                    if i:
                        f.write(np.zeros(int(self.rate*gap_ms/1000), dtype=np.float32))
                    f.write(np.clip(wav, -1, 1))
            tmp.replace(out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return out
