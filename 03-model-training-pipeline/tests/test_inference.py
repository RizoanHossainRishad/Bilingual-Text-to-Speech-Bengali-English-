"""Check checkpoint identity, WAV timings, and the scope of inference settings."""
import json
import tempfile
import unittest
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, call, patch, sentinel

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
        times = []
        with patch('source.core.inference.perf_counter', side_effect=[1, 1.125, 2, 2.25]):
            self.assertEqual(self.generate('Hi Hi', max_chars=2, gap_ms=15,
                                           record_model_inference=times.append), self.output)
        self.assertEqual(times, [0.125, 0.25])
        self.assertEqual(sf.info(self.output).frames, 19)

    def test_cuda_timer_waits_for_the_model_stream(self):
        self.engine.device = torch.device('cuda:0')
        events = Mock()
        events.clock.side_effect = [2, 3]
        events.infer.return_value = {'model_outputs': sentinel.samples}
        self.engine.model.inference = events.infer
        stream = SimpleNamespace(synchronize=events.synchronize)
        with patch('source.core.inference.torch.cuda.current_stream', return_value=stream) as current_stream, \
                patch('source.core.inference.perf_counter', events.clock):
            self.assertIs(self.engine._infer_chunk(sentinel.x, sentinel.aux, events.record), sentinel.samples)
        current_stream.assert_called_once_with(self.engine.device)
        self.assertEqual(events.mock_calls, [
            call.synchronize(), call.clock(), call.infer(sentinel.x, aux_input=sentinel.aux),
            call.synchronize(), call.clock(), call.record(1),
        ])


class InferenceCheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        for name, content in {'speaker_map': {'speaker': 0}, 'language_map': {'en': 0},
                              'vocabulary': ['H', 'i']}.items():
            (self.run / f'{name}.json').write_text(json.dumps(content), encoding='utf-8')

    def load(self, filename='best_model.pth'):
        model = torch.nn.Linear(1, 1, bias=False)
        model.tokenizer = SimpleNamespace(characters=SimpleNamespace(vocab=['H', 'i']))
        with patch('source.core.inference.VitsConfig'), patch('source.core.inference.make_model', return_value=model):
            return VitsInference(self.run, checkpoint=filename, device='cpu')

    def test_loaded_metadata_survives_best_checkpoint_replacement(self):
        original = self.run / 'best_model.pth'
        torch.save({'model': {'weight': torch.tensor([[1.]])}, 'step': 20, 'epoch': 0}, original)
        engine = self.load()

        replacement = self.run / 'best_model_40.pth'
        torch.save({'model': {'weight': torch.tensor([[2.]])}, 'step': 40, 'epoch': 1}, replacement)
        replacement.replace(original)

        self.assertEqual(engine.checkpoint, {'filename': 'best_model.pth', 'step': 20, 'epoch': 0, 'device': 'cpu'})
        self.assertEqual(engine.model.weight.item(), 1)
        newer_engine = self.load()
        self.assertEqual(newer_engine.checkpoint['step'], 40)
        self.assertEqual(newer_engine.model.weight.item(), 2)

    def test_weights_only_checkpoint_has_no_invented_progress(self):
        filename = 'checkpoint_70.pth'
        torch.save({'model': {'weight': torch.tensor([[1.]])}}, self.run / filename)
        self.assertEqual(self.load(filename).checkpoint, {'filename': filename, 'device': 'cpu'})
