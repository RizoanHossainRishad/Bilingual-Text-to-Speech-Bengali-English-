"""Check that per-request inference settings stay scoped to a single WAV."""
import tempfile
import unittest
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import soundfile as sf
import torch

from source.core.inference import VitsInference


class InferenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / 'speech.wav'
        self.engine = VitsInference.__new__(VitsInference)
        self.engine.device = torch.device('cpu')
        self.engine.rate = 1000
        self.engine.speakers = {'speaker': 0}
        self.engine.languages = {'en': 0}
        self.engine.vocab = set('Hi. ')
        self.engine._synthesis_lock = Lock()
        self.engine.model = SimpleNamespace(
            length_scale=1.0, inference_noise_scale=0.667,
            inference_noise_scale_dp=1.0, max_inference_len=256,
            tokenizer=SimpleNamespace(text_to_ids=lambda text, language: list(range(len(text)))),
            inference=Mock(side_effect=self.render),
        )
        self.calls = []

    def render(self, x, aux_input):
        model = self.engine.model
        self.calls.append((model.length_scale, model.inference_noise_scale,
                           model.inference_noise_scale_dp, model.max_inference_len,
                           aux_input['durations']))
        return {'model_outputs': torch.rand(1, 1, 2)}

    def generate(self, text='Hi', **options):
        return self.engine.synthesize(text, 'speaker', 'en', self.output, **options)

    def test_overrides_and_seed_do_not_leak_to_the_next_request(self):
        rng = torch.random.get_rng_state()
        options = dict(length_scale=1.2, inference_noise_scale=0.5,
                       inference_noise_scale_dp=0.0, max_inference_len=0, seed=0)
        first = self.generate(**options).read_bytes()
        self.assertEqual(self.generate(**options).read_bytes(), first)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.generate()
        self.assertEqual(self.calls[0], (1.2, 0.5, 0.0, None, None))
        self.assertEqual(self.calls[-1], (1.0, 0.667, 1.0, 256, None))

    def test_settings_and_output_are_restored_after_a_failure(self):
        self.output.write_bytes(b'previous output')
        self.engine.model.inference.side_effect = RuntimeError('synthesis failed')
        rng = torch.random.get_rng_state()
        with self.assertRaisesRegex(RuntimeError, 'synthesis failed'):
            self.generate(length_scale=1.2, seed=42)
        self.assertEqual(self.engine.model.length_scale, 1.0)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertEqual(self.output.read_bytes(), b'previous output')
        self.assertFalse(self.output.with_suffix('.tmp.wav').exists())

    def test_token_durations_require_exactly_one_chunk_and_one_value_per_token(self):
        self.generate(durations=[0, 12])
        self.assertEqual(self.calls[-1][-1].tolist(), [[0, 12]])
        with self.assertRaisesRegex(ValueError, 'Enter 2 manual durations'):
            self.generate(durations=[12])
        with self.assertRaisesRegex(ValueError, 'one chunk'):
            self.generate('Hi. Hi.', durations=[0, 12])
        with self.assertRaisesRegex(ValueError, 'whole frames'):
            self.generate(durations=[0, 4097])

    def test_chunk_size_and_pause_control_output_length(self):
        self.generate('Hi Hi', max_chars=2, gap_ms=15)
        self.assertEqual(sf.info(self.output).frames, 19)
