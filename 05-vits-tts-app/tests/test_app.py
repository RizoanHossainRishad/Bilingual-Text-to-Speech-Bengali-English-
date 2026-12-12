"""Exercise the WAV API and Streamlit result panel with local test doubles."""
import json
import os
import sys
import unittest
import wave
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from vits_tts_backend import main, scoring

FRONTEND = Path(__file__).resolve().parents[1] / 'frontend/app.py'


class AppTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.speaker = json.dumps(['bn', 'dataset', 'speaker'])
        self.request = {'text': 'আমি।', 'language': 'bn', 'speaker': self.speaker, 'seed': 0, 'length_scale': 1.2}
        self.checkpoint = {'filename': 'best_model.pth', 'device': 'cpu', 'step': 20, 'epoch': 0}
        stream = BytesIO()
        with wave.open(stream, 'wb') as wav:
            wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\0\0' * 32000)
        self.audio = stream.getvalue()
        self.engine = SimpleNamespace(
            checkpoint=self.checkpoint, rate=24000,
            languages={'bn': 0, 'en': 1}, speakers={self.speaker: 0, 'legacy': 1},
            synthesize=Mock(side_effect=self.write_wav),
            model=SimpleNamespace(length_scale=1.0, inference_noise_scale=0.667,
                                  inference_noise_scale_dp=1.0, max_inference_len=None,
                                  args=SimpleNamespace(use_sdp=True)),
        )

    def write_wav(self, text, speaker, language, output, *, record_model_inference, **options):
        record_model_inference(0.125)
        record_model_inference(0.25)
        output.write_bytes(self.audio)

    def client(self, enable_scoring=False):
        self.stack.enter_context(patch.dict(os.environ, {
            'VITS_ENABLE_UTMOSV2': str(int(enable_scoring)), 'VITS_UTMOSV2_DEVICE': 'cpu',
        }))
        self.stack.enter_context(patch.object(main, 'load_engine', return_value=self.engine))
        return self.stack.enter_context(TestClient(main.app))

    def test_metadata_and_wav_compatibility_with_additive_timings(self):
        client = self.client()
        metadata = client.get('/metadata').json()
        self.assertEqual(metadata['checkpoint'], self.checkpoint)
        self.assertEqual(metadata['speakers_by_language'], {'bn': [self.speaker, 'legacy'], 'en': ['legacy']})
        self.assertEqual(metadata['inference_parameters']['length_scale']['default'], 1.0)

        with patch.object(main, 'perf_counter', side_effect=[20, 21]):
            response = client.post('/synthesize', json=self.request)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['content-type'], 'audio/wav')
        self.assertEqual(response.content, self.audio)
        self.assertEqual(json.loads(response.headers['X-VITS-Checkpoint']), self.checkpoint)
        self.assertEqual(self.engine.synthesize.call_args.args[:3], ('আমি।', self.speaker, 'bn'))
        self.assertEqual(self.engine.synthesize.call_args.kwargs['seed'], 0)
        self.assertEqual(self.engine.synthesize.call_args.kwargs['length_scale'], 1.2)
        with wave.open(BytesIO(response.content)) as wav:
            self.assertEqual(wav.getsampwidth(), 2)
            self.assertEqual(int(response.headers['X-VITS-Sample-Rate']), wav.getframerate())
            self.assertEqual(float(response.headers['X-VITS-Audio-Seconds']), wav.getnframes() / wav.getframerate())
        self.assertEqual(float(response.headers['X-VITS-Synthesis-Seconds']), 1)
        self.assertEqual(float(response.headers['X-VITS-Model-Inference-Seconds']), 0.375)
        self.assertEqual(float(response.headers['X-VITS-RTF']), 0.25)

    def test_score_loads_pinned_weights_lazily_and_scores_exact_wav_on_cpu(self):
        def predict(*, input_path, device, num_workers, remove_silent_section, verbose):
            self.assertEqual(input_path.read_bytes(), self.audio)
            self.assertEqual(device, 'cpu')
            self.assertEqual(num_workers, 0)
            self.assertFalse(remove_silent_section)
            return 3.75

        create_model = Mock(return_value=SimpleNamespace(predict=predict))
        with patch('huggingface_hub.hf_hub_download', return_value='cached-fold0.pth') as download, \
                patch.dict(sys.modules, {'utmosv2': SimpleNamespace(create_model=create_model)}), \
                patch.object(scoring, 'perf_counter', side_effect=[10, 12, 20, 20.5]):
            client = self.client(enable_scoring=True)
            self.assertTrue(client.get('/metadata').json()['utmosv2_enabled'])
            wav = client.post('/synthesize', json=self.request).content
            download.assert_not_called()
            create_model.assert_not_called()

            first = client.post('/score/utmosv2', content=wav, headers={'Content-Type': 'audio/wav'})
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.json(), {'predicted_mos': 3.75, 'scoring_seconds': 2.0})
            second = client.post('/score/utmosv2', content=wav, headers={'Content-Type': 'audio/wav'})
            self.assertEqual(second.json(), {'predicted_mos': 3.75, 'scoring_seconds': 0.5})

        download.assert_called_once_with(
            'sarulab-speech/UTMOSv2', 'fold0_s42_best_model.pth', revision='506474f2b33dc77c234d668cc419be1861899cad',
            token=False,
        )
        create_model.assert_called_once_with(pretrained=True, checkpoint_path='cached-fold0.pth', device='cpu')

    def test_invalid_wav_never_loads_the_scorer(self):
        client = self.client(enable_scoring=True)
        with patch.object(scoring, 'load_utmosv2') as load:
            response = client.post('/score/utmosv2', content=self.audio[:-1], headers={'Content-Type': 'audio/wav'})
            self.assertEqual(response.status_code, 422)
            load.assert_not_called()

    def test_scoring_is_optional(self):
        client = self.client()
        self.assertFalse(client.get('/metadata').json()['utmosv2_enabled'])
        self.assertEqual(client.post('/score/utmosv2', content=self.audio).status_code, 503)
        self.assertEqual(client.post('/synthesize', json=self.request).content, self.audio)

    def test_result_keeps_checkpoint_and_audio_when_scoring_fails_then_retries(self):
        client = self.client(enable_scoring=True)

        def post(url, **options):
            path = urlsplit(url).path
            if path == '/synthesize':
                return client.post(path, json=options['json'])
            self.assertEqual(options['data'], self.audio)
            return client.post(path, content=options['data'], headers=options['headers'])

        model = Mock()
        model.predict.return_value = 3.75
        with patch('requests.get', side_effect=lambda url, **_: client.get(urlsplit(url).path)), \
                patch('requests.post', side_effect=post), \
                patch.object(scoring, 'load_utmosv2', side_effect=[FileNotFoundError('missing weights'), model]):
            ui = AppTest.from_file(str(FRONTEND)).run()
            self.assertEqual(ui.title[0].value, 'VITS Inference')
            ui.text_area[0].input(self.request['text']).run()
            ui.button[0].click().run()
            self.assertFalse(ui.exception)
            self.assertEqual([m.label for m in ui.metric], [
                'Audio duration', 'Sample rate', 'Real-time factor (RTF)', 'Request latency',
                'Server synthesis time', 'Model inference time',
            ])
            self.assertEqual(ui.metric[0].value, '4.000 s')
            self.assertEqual(ui.metric[1].value, '8,000 Hz')

            self.engine.checkpoint = {**self.checkpoint, 'step': 40}
            with self.assertLogs('vits_tts_backend.main', level='ERROR'):
                ui.button[1].click().run()
            self.assertIn('UTMOSv2 is unavailable', ui.warning[0].value)
            self.assertTrue(ui.get('audio'))
            self.assertTrue(ui.get('download_button'))
            self.assertIn('Step 40', ui.caption[0].value)
            self.assertIn('Step 20', ui.caption[1].value)

            ui.button[1].click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(ui.metric[-2].value, '3.75')
            self.assertEqual(ui.metric[-1].label, 'Scoring time')
            self.assertIn('exploratory', ui.caption[-1].value)
            ui.button[0].click().run()
            self.assertIn('Step 40', ui.caption[1].value)
            self.assertEqual(ui.metric[-1].label, 'Model inference time')
