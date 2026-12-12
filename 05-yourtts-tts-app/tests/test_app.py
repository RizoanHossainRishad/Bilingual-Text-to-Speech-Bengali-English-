"""Reference and saved speaker contracts through the local app API."""
import json
import os
import tempfile
import unittest
import wave
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch, sentinel

import torch
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from source.core.inference import YourTTSInference
from yourtts_backend import main, reference, scoring


def wav(seconds=4, samples=b'\x00\x10\x00\xf0'):
    stream = BytesIO()
    with wave.open(stream, 'wb') as audio:
        audio.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
        audio.writeframes(samples * (int(seconds * 16000) // len(samples)))
    return stream.getvalue()


class AppTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.work = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.config = {'text': 'Hi.', 'language': 'en', 'seed': 0}
        self.audio = wav()
        self.checkpoint = {'filename': 'best_model.pth', 'step': 20, 'epoch': 0, 'device': 'cpu'}
        self.engine = SimpleNamespace(
            checkpoint=self.checkpoint, rate=22050, speakers={'speaker': 0}, languages={'en': 0},
            model=SimpleNamespace(length_scale=1., inference_noise_scale=0.667, inference_noise_scale_dp=1.,
                                  max_inference_len=None, embedded_speaker_dim=3, args=SimpleNamespace(use_sdp=True)),
            synthesize=Mock(side_effect=self.render),
        )

    def render(self, text, speaker, language, output, *, record_model_inference, **kwargs):
        record_model_inference(0.125)
        record_model_inference(0.25)
        output.write_bytes(self.audio)

    def client(self, enable_scoring=False):
        self.stack.enter_context(patch.dict(os.environ, {
            'YOURTTS_ENCODER_DIR': str(self.work),
            'YOURTTS_ENABLE_UTMOSV2': str(int(enable_scoring)),
        }))
        self.stack.enter_context(patch.object(main, 'load_engine', return_value=self.engine))
        return self.stack.enter_context(TestClient(main.app))

    def upload(self, client, audio):
        return client.post('/synthesize/reference', data={'settings': json.dumps(self.config)},
                           files={'reference': ('sample.wav', audio, 'audio/wav')})

    def test_saved_json_wav_and_metrics(self):
        client = self.client()
        self.assertEqual(client.get('/metadata').json()['checkpoint'], self.checkpoint)
        self.assertEqual(client.get('/metadata').json()['speakers_by_language'], {'en': ['speaker']})
        with patch.object(main, 'perf_counter', side_effect=[20, 21]):
            response = client.post('/synthesize', json={**self.config, 'speaker': 'speaker'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['content-type'], 'audio/wav')
        self.assertEqual(response.content, self.audio)
        self.assertEqual(json.loads(response.headers['X-YourTTS-Checkpoint']), self.checkpoint)
        self.assertEqual(int(response.headers['X-YourTTS-Sample-Rate']), 8000)
        self.assertEqual(float(response.headers['X-YourTTS-Audio-Seconds']), 4)
        self.assertEqual(float(response.headers['X-YourTTS-Model-Inference-Seconds']), 0.375)
        self.assertEqual(float(response.headers['X-YourTTS-RTF']), 0.25)
        self.assertEqual(self.engine.synthesize.call_args.args[:3], ('Hi.', 'speaker', 'en'))
        self.assertEqual(self.engine.synthesize.call_args.kwargs['seed'], 0)
        self.assertNotIn('d_vector', self.engine.synthesize.call_args.kwargs)

    def test_reference_reuses_encoder_and_keeps_preparation_outside_rtf(self):
        client = self.client()
        seen = []

        def embed(path):
            with wave.open(str(path)) as prepared:
                self.assertEqual(prepared.getframerate(), 22050)
                self.assertEqual(prepared.getsampwidth(), 2)
            seen.append(path)
            return [0.5, 0.5, 0.5]

        encoder = Mock(compute_embedding_from_clip=Mock(side_effect=embed))
        with patch('data_pipeline.vectors.verify_encoder_assets', return_value=['model', 'config']), \
                patch('data_pipeline.vectors.load_speaker_encoder', return_value=encoder) as load, \
                patch.object(main, 'perf_counter', side_effect=[10, 13, 13, 14, 20, 21, 21, 22]):
            load.assert_not_called()
            response = self.upload(client, wav(seconds=1))
            repeated = self.upload(client, wav(seconds=1))
        load.assert_called_once_with(['model', 'config'])
        self.assertEqual(encoder.compute_embedding_from_clip.call_count, 2)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(repeated.status_code, 200)
        self.assertEqual(response.content, self.audio)
        self.assertEqual(float(response.headers['X-YourTTS-Reference-Seconds']), 3)
        self.assertEqual(float(response.headers['X-YourTTS-Synthesis-Seconds']), 1)
        self.assertEqual(float(response.headers['X-YourTTS-RTF']), 0.25)
        self.assertEqual(self.engine.synthesize.call_args.args[:3], ('Hi.', None, 'en'))
        self.assertEqual(self.engine.synthesize.call_args.kwargs['d_vector'].tolist(), [0.5] * 3)
        self.assertTrue(all(not path.exists() for path in seen))

    def test_invalid_references_never_load_the_encoder(self):
        client = self.client()
        with patch('data_pipeline.vectors.load_speaker_encoder') as load:
            for audio in (b'', b'not a wav', wav(0.2), wav(7), wav(1, b'\0\0'), wav(1, b'\0\x10')):
                with self.subTest(size=len(audio)):
                    self.assertEqual(self.upload(client, audio).status_code, 422)
            with patch.object(main, 'MAX_REFERENCE_BYTES', 1024):
                self.assertEqual(self.upload(client, wav(1)).status_code, 413)
                self.assertEqual(self.upload(client, wav(4)).status_code, 413)
            load.assert_not_called()
        self.engine.synthesize.assert_not_called()

    def test_encoder_missing_and_invalid_dimensions_leave_saved_mode_available(self):
        client = self.client()
        with self.assertLogs('yourtts_backend.main'):
            missing = self.upload(client, wav(1))
        self.assertEqual(missing.status_code, 503)
        self.assertIn('YOURTTS_ENCODER_DIR', missing.json()['detail'])
        self.assertIn('model_se.pth.tar', missing.json()['detail'])
        self.assertNotIn(str(self.work), missing.json()['detail'])
        stub = SimpleNamespace(compute_embedding_from_clip=lambda path: [0.5])
        with patch('data_pipeline.vectors.verify_encoder_assets'), \
                patch('data_pipeline.vectors.load_speaker_encoder', return_value=stub):
            wrong_dimension = self.upload(client, wav(1))
        self.assertEqual(wrong_dimension.status_code, 422)
        self.assertIn('3-value', wrong_dimension.json()['detail'])
        self.assertEqual(client.post('/synthesize', json={**self.config, 'speaker': 'speaker'}).content, self.audio)

    def test_scoring_failure_preserves_clip_and_retry_scores_exact_wav(self):
        from urllib.parse import urlsplit

        client = self.client(enable_scoring=True)

        def post(url, **options):
            route = urlsplit(url).path
            if route == '/synthesize':
                return client.post(route, json=options['json'])
            if route == '/synthesize/reference':
                self.assertEqual(options['files']['reference'][1], self.audio)
                return client.post(route, data=options['data'], files=options['files'])
            return client.post(route, content=options['data'], headers=options['headers'])

        def predict(input_path, **options):
            self.assertEqual(input_path.read_bytes(), self.audio)
            self.assertEqual(options['device'], 'cpu')
            return 3.75

        frontend = Path(__file__).resolve().parents[1] / 'frontend/app.py'
        with patch('requests.get', side_effect=lambda url, **_: client.get(urlsplit(url).path)), \
                patch('requests.post', side_effect=post), \
                patch.object(scoring, 'load_utmosv2', side_effect=[
                    FileNotFoundError('missing weights'), SimpleNamespace(predict=predict),
                ]):
            ui = AppTest.from_file(str(frontend)).run()
            self.assertEqual(ui.title[0].value, 'YourTTS Inference')
            self.assertEqual(ui.radio[0].value, 'Saved speaker')
            ui.text_area[0].input('Hi.').run()
            ui.button[0].click().run()
            self.engine.checkpoint = {**self.checkpoint, 'step': 40}
            with self.assertLogs('yourtts_backend.main'):
                ui.button[1].click().run()
            self.assertIn('unavailable', ui.warning[0].value)
            self.assertTrue(ui.get('audio'))
            self.assertTrue(ui.get('download_button'))
            self.assertIn('Step 40', ui.caption[0].value)
            self.assertIn('Step 20', ui.caption[1].value)
            ui.button[1].click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(ui.metric[-2].value, '3.75')
            ui.radio[0].set_value('Reference audio').run()
            self.assertTrue(ui.get('file_uploader'))
            self.assertTrue(ui.number_input)
            with patch('streamlit.file_uploader', return_value=BytesIO(self.audio)), \
                    patch.object(reference.ReferenceEncoder, 'prepare', return_value=[0.5] * 3):
                ui.run()
                ui.button[0].click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(ui.metric[-1].label, 'Reference preparation time')

    def test_cuda_model_timer_waits_for_inference_on_the_current_stream(self):
        engine = YourTTSInference.__new__(YourTTSInference)
        engine.device = torch.device('cuda:0')
        events = Mock()
        events.clock.side_effect = [2, 3]
        events.infer.return_value = {'model_outputs': sentinel.samples}
        engine.model = SimpleNamespace(inference=events.infer)
        stream = SimpleNamespace(synchronize=events.synchronize)
        with patch('source.core.inference.torch.cuda.current_stream', return_value=stream) as current, \
                patch('source.core.inference.perf_counter', events.clock):
            self.assertIs(engine._infer_chunk(sentinel.x, sentinel.aux, events.record), sentinel.samples)
        current.assert_called_once_with(engine.device)
        self.assertEqual(events.mock_calls, [
            call.synchronize(), call.clock(), call.infer(sentinel.x, aux_input=sentinel.aux),
            call.synchronize(), call.clock(), call.record(1),
        ])

    def test_checkpoint_metadata_comes_from_loaded_weights(self):
        for name, data in {'speaker_map': {'speaker': 0}, 'language_map': {'en': 0},
                           'vocabulary': ['H', 'i'], 'speaker_vectors': {'speaker': [0.5] * 3}}.items():
            (self.work / f'{name}.json').write_text(json.dumps(data), encoding='utf-8')
        model = torch.nn.Linear(1, 1, bias=False)
        model.tokenizer = SimpleNamespace(characters=SimpleNamespace(vocab=['H', 'i']))
        alias = self.work / 'best_model.pth'
        torch.save({'model': {'weight': torch.tensor([[1.]])}, 'step': 20}, alias)
        with patch('source.core.inference.VitsConfig'), patch('source.core.inference.make_model', return_value=model):
            engine = YourTTSInference(self.work, device='cpu')
        update = self.work / 'replacement.pth'
        torch.save({'model': {'weight': torch.tensor([[2.]])}, 'step': 40}, update)
        update.replace(alias)
        self.assertEqual(engine.checkpoint, {'filename': 'best_model.pth', 'step': 20, 'device': 'cpu'})
        self.assertEqual(model.weight.item(), 1)
