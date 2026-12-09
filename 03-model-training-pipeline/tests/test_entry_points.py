"""Check config compatibility and the launch boundary around legacy files."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_pipeline.pipeline import write_json
from source.config.run_spec import build_spec
from source.config.settings import load_settings, runtime_output_path
from source.core.launch import launch


class EntryPointTests(unittest.TestCase):
    def test_legacy_paths_are_read_only_for_new_commands(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            legacy = root / '.vits'
            legacy.mkdir()
            spec = legacy / 'run_spec.json'
            spec.touch()
            alias = root / 'alias'
            alias.symlink_to(legacy, target_is_directory=True)
            with patch('source.config.settings.PROJECT_ROOT', root):
                with self.assertRaisesRegex(ValueError, 'outside the legacy'):
                    launch(spec)
                with self.assertRaisesRegex(ValueError, 'outside the legacy'):
                    runtime_output_path(alias / 'runs')
            self.assertEqual(list(legacy.iterdir()), [spec])

    def test_resume_writes_to_new_root_with_saved_batches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / 'data'
            write_json(data / 'manifest.json', {'character_counts': {}, 'provenance': {}, 'samples': []})
            settings = {**load_settings(), 'data_root': str(data), 'output_dir': str(root / 'runs'),
                        'mode': 'full', 'init_mode': 'scratch', 'resume_dir': None, 'checkpoint_path': None}
            saved = {**build_spec(settings), 'batch_size': 32, 'eval_batch_size': 16, 'world_size': 2}
            previous = root / '.vits' / 'runs' / 'previous'
            write_json(previous / 'run_spec.json', saved)

            with patch('source.config.settings.PROJECT_ROOT', root):
                spec = build_spec({**settings, 'init_mode': 'resume', 'resume_dir': str(previous),
                                   'epochs_per_session': 2})

            self.assertEqual((spec['batch_size'], spec['eval_batch_size'], spec['expected_world_size']), (32, 16, 2))
            self.assertEqual(Path(spec['resume_dir']), previous)
            self.assertEqual(Path(spec['output_dir']), root / 'runs')
            self.assertEqual(spec['epochs_per_session'], 2)
            self.assertFalse((root / 'runs').exists())

    def test_partial_yaml_preserves_other_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'override.yml'
            path.write_text('batch_size: 12\nwandb:\n  mode: offline\n', encoding='utf-8')
            settings = load_settings(path)
        defaults = load_settings()
        self.assertEqual(settings['batch_size'], 12)
        self.assertEqual(settings['eval_batch_size'], defaults['eval_batch_size'])
        self.assertEqual(settings['wandb'], {**defaults['wandb'], 'mode': 'offline'})
