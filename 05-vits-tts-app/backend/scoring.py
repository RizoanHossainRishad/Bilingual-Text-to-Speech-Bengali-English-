"""Score generated WAV files with the optional official UTMOSv2 model."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

WEIGHTS_REPO = 'sarulab-speech/UTMOSv2'
WEIGHTS_REVISION = '506474f2b33dc77c234d668cc419be1861899cad'
WEIGHTS_FILENAME = 'fold0_s42_best_model.pth'


def load_utmosv2():
    import utmosv2
    from huggingface_hub import hf_hub_download

    checkpoint = hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILENAME, revision=WEIGHTS_REVISION, token=False)
    return utmosv2.create_model(pretrained=True, checkpoint_path=checkpoint, device='cpu')


class UTMOSv2Scorer:
    """Load one scorer on demand and reuse it across serialized API calls."""

    def __init__(self, device: str):
        self.device = device
        self._model = None

    def score(self, audio: bytes | bytearray) -> dict[str, float]:
        started = perf_counter()
        if self._model is None:
            self._model = load_utmosv2()
        with TemporaryDirectory(prefix='vits-score-') as work:
            audio_path = Path(work) / 'speech.wav'
            audio_path.write_bytes(audio)
            score = float(self._model.predict(
                input_path=audio_path, device=self.device, num_workers=0,
                remove_silent_section=False, verbose=False,
            ))
        if not math.isfinite(score):
            raise ValueError('UTMOSv2 returned a non-finite score')
        return {'predicted_mos': score, 'scoring_seconds': perf_counter() - started}
