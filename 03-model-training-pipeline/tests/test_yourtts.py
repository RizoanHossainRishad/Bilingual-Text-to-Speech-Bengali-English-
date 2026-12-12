"""Config, portable paths, notebook exports and d-vector model contracts."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from source.config.settings import DEFAULT_CONFIG, PROJECT_ROOT, load_settings
from source.core.model import make_model
from source.core.train_yourtts import make_config
from source.core.training_session import restore_rng, rng_state


class SettingsTests(unittest.TestCase):
    def test_cpu_and_relative_paths(self):
        with patch.dict(os.environ, {'YOURTTS_GPU_IDS': 'cpu', 'YOURTTS_DATA_ROOT': 'data/example'}):
            cfg = load_settings()
        self.assertEqual(cfg['data_root'], str(PROJECT_ROOT / 'data/example'))
        self.assertFalse(cfg['mixed_precision'])
        self.assertEqual(cfg['steps_per_epoch'], 10)

    def test_reject_resume_without_run(self):
        with patch.dict(os.environ, {'YOURTTS_INIT_MODE': 'resume'}):
            with self.assertRaisesRegex(ValueError, 'previous run directory'):
                load_settings()

    def test_reject_duplicate_devices_and_data_writes(self):
        with patch.dict(os.environ, {'YOURTTS_GPU_IDS': '0,00'}):
            with self.assertRaisesRegex(ValueError, 'distinct'):
                load_settings()
        with patch.dict(os.environ, {'YOURTTS_OUTPUT_DIR': 'data/prepared/runs'}):
            with self.assertRaisesRegex(ValueError, 'outside the prepared data'):
                load_settings()

    def test_dotenv_skips_blank_and_respects_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / '.env'
            env_file.write_text('HF_TOKEN=from-file\nWANDB_API_KEY=\n')
            with patch.dict(os.environ, {'YOURTTS_ENV_FILE': str(env_file), 'HF_TOKEN': 'from-env'}):
                load_settings()
                self.assertEqual(os.environ['HF_TOKEN'], 'from-env')

    def test_config_uses_root_env_and_prefers_nested_yaml(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = root / 'source/config/config.yml'
            nested.parent.mkdir(parents=True)
            original = yaml.safe_load(DEFAULT_CONFIG.read_text())
            (root / 'config.yml').write_text(yaml.safe_dump(dict(original, seed=75)))
            (root / '.env').write_text('HF_TOKEN=from-root\n')
            with patch.multiple('source.config.settings', PROJECT_ROOT=root, DEFAULT_CONFIG=nested):
                with patch.dict(os.environ, {'YOURTTS_GPU_IDS': 'cpu'}, clear=True):
                    self.assertEqual(load_settings(nested)['seed'], 75)
                    self.assertEqual(os.environ['HF_TOKEN'], 'from-root')
                    nested.write_text(yaml.safe_dump(dict(original, seed=76)))
                    self.assertEqual(load_settings(nested)['seed'], 76)

    def test_standard_epochs_and_full_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.yml'
            cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
            cfg.update(mode='full', steps_per_epoch=None)
            path.write_text(yaml.safe_dump(cfg))
            resolved = load_settings(path)
        self.assertIsNone(resolved['steps_per_epoch'])
        self.assertEqual(resolved['batch_size'], 8)


class YourTTSTests(unittest.TestCase):
    def test_speaker_and_language_conditioning(self):
        spec = load_settings()
        spec.update(run_name='unit-test', distributed_url='env://', print_step=10)
        rows = [
            dict(text='আমি।', speaker_name='bengali', language='bn', audio_unique_name='a', frames=22050),
            dict(text='Hello.', speaker_name='english', language='en', audio_unique_name='b', frames=22050),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'vectors.pth'
            torch.save({
                key: {'name': row['speaker_name'], 'embedding': [0.125] * 512}
                for key, row in zip('ab', rows, strict=True)
            }, path)
            spec['d_vector_file'] = str(path)
            config, speakers, languages = make_config(spec, rows, rows)
            model = make_model(config, speakers, languages)
            self.assertEqual(model.embedded_speaker_dim, 512)
            self.assertFalse(hasattr(model, 'emb_g'))
            self.assertEqual(model.language_manager.name_to_id, {'bn': 0, 'en': 1})
            self.assertEqual(len(model.speaker_manager.get_embedding_by_clip('a')), 512)
            for row in rows:
                ids = model.tokenizer.text_to_ids(row['text'], language=row['language'])
                self.assertTrue(ids)
                self.assertLess(max(ids), model.tokenizer.characters.num_chars)

    def test_torch_rng_roundtrip(self):
        original = rng_state()
        expected = torch.rand(4)
        restore_rng(original)
        torch.testing.assert_close(torch.rand(4), expected)

    def test_notebook_sync_and_embedded_compilation(self):
        stage = PROJECT_ROOT / '03-model-training-pipeline'
        subprocess.run([sys.executable, str(stage / 'scripts/sync_notebook.py'), '--check'], check=True)
        path = next((stage / 'notebook').glob('*.ipynb'))
        for i, cell in enumerate(json.loads(path.read_text())['cells']):
            if cell['cell_type'] != 'code':
                continue
            name = cell['metadata'].get('embedded_file')
            if name:
                self.assertTrue(cell['source'][0].startswith('%%writefile '))
                self.assertFalse(cell['metadata'].get('jupyter', {}).get('source_hidden'))
            else:
                compile(''.join(cell['source']), f'notebook:{i}', 'exec')

    @unittest.skipUnless(importlib.util.find_spec('IPython'), 'Notebook export requires IPython')
    def test_notebook_writefile_export_and_config_preservation(self):
        stage = PROJECT_ROOT / '03-model-training-pipeline'
        path = next((stage / 'notebook').glob('*.ipynb'))
        with tempfile.TemporaryDirectory(prefix='yourtts export ') as temporary:
            root = Path(temporary) / 'project'
            env = {**os.environ, 'YOURTTS_NOTEBOOK_ROOT': str(root),
                   'IPYTHONDIR': str(Path(temporary) / 'ipython')}
            command = [sys.executable, str(stage / 'scripts/verify_notebook.py'), '--export-only']
            subprocess.run(command, env=env, check=True, capture_output=True)
            for cell in json.loads(path.read_text())['cells']:
                if name := cell['metadata'].get('embedded_file'):
                    self.assertEqual((root / name).read_bytes(), ''.join(cell['source'][1:]).encode('utf-8'))

            config = root / 'source/config/config.yml'
            custom_config = b'batch_size: 32\n'
            config.write_bytes(custom_config)
            subprocess.run(command, env=env, check=True, capture_output=True)
            self.assertEqual(config.read_bytes(), custom_config)
            self.assertEqual(config.with_name('config.notebook-default.yml').read_bytes(),
                             DEFAULT_CONFIG.read_bytes())

            config.unlink()
            legacy = root / 'config.yml'
            legacy.write_bytes(custom_config)
            subprocess.run(command, env=env, check=True, capture_output=True)
            self.assertFalse(config.exists())
            self.assertEqual(legacy.read_bytes(), custom_config)
