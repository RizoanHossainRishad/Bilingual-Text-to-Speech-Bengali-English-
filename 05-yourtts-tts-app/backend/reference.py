"""Prepare a temporary reference WAV and extract its training-compatible d-vector."""
from pathlib import Path

MAX_REFERENCE_BYTES = 8 * 1024 * 1024


class EncoderUnavailable(RuntimeError):
    """The local encoder bundle could not be loaded."""


class ReferenceEncoder:
    def __init__(self, asset_dir: Path):
        self.asset_dir = asset_dir
        self._encoder = None

    def prepare(self, audio: bytes, work: Path, dimension: int):
        import soundfile as sf
        import torch
        from data_pipeline.pipeline import MAX_SECONDS, MIN_SECONDS, RATE, decode_audio
        from data_pipeline.vectors import load_speaker_encoder, verify_encoder_assets

        try:
            pcm, _ = decode_audio({'bytes': audio}, reject_constant=True)
        except sf.LibsndfileError as exc:
            raise ValueError('Upload a complete mono WAV file.') from exc
        except ValueError as exc:
            raise ValueError(
                f'Use a mono WAV with audible speech, {MIN_SECONDS:g} to {MAX_SECONDS:g} seconds long ({exc}).'
            ) from exc

        if self._encoder is None:
            try:
                try:
                    paths = verify_encoder_assets(self.asset_dir)
                except (FileNotFoundError, ValueError) as exc:
                    raise EncoderUnavailable(
                        f'{exc}. Place the verified encoder files in YOURTTS_ENCODER_DIR and retry.'
                    ) from exc
                self._encoder = load_speaker_encoder(paths)
            except EncoderUnavailable:
                raise
            except Exception as exc:
                raise EncoderUnavailable(
                    'Could not load the speaker encoder. Check the encoder files and the API log.'
                ) from exc

        path = work / 'reference.wav'
        sf.write(path, pcm, RATE, subtype='PCM_16')
        try:
            vector = torch.as_tensor(self._encoder.compute_embedding_from_clip(path), dtype=torch.float32)
        except Exception as exc:
            raise ValueError('The encoder could not read the reference. Try another clip with clear speech.') from exc
        if vector.shape != (dimension,) or not torch.isfinite(vector).all() or not vector.any():
            raise ValueError(f'Reference audio must produce a usable {dimension}-value speaker vector.')
        return vector
