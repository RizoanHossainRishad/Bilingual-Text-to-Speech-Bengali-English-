"""Cover notebook setup, child processes, data limits, and run backups."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from source.adapters import notebook
from source.adapters.notebook import RUN_FILES, export_run, gpu_request, resolve_devices, stage_resume
from source.config.run_spec import prepare_data
from source.core import launch
from test_pipeline import row


class NotebookRuntimeTests(unittest.TestCase):
    def test_launcher_reports_failed_rank_and_forces_headless_worker_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec = root / 'run_spec.json'
            spec.write_text(json.dumps({
                'output_dir': str(root / 'runs'), 'gpu_ids': 'cpu',
                'init_mode': 'scratch', 'run_name': 'worker-test',
            }))
            worker = Mock()
            worker.poll.return_value = 7
            with patch.dict(os.environ, {'MPLBACKEND': 'module://matplotlib_inline.backend_inline'}), \
                 patch.object(launch.subprocess, 'Popen', return_value=worker) as start:
                with self.assertRaisesRegex(RuntimeError, r'rank 0 \(exit 7\).*Run directory'):
                    launch.launch(spec)
            self.assertEqual(start.call_args.kwargs['env']['MPLBACKEND'], 'Agg')

    def test_subprocess_forces_a_headless_backend_and_streams_failure_output(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        cmd = [sys.executable, '-c', (
            'import os, sys; print(os.environ["MPLBACKEND"]); '
            'print("child traceback detail", file=sys.stderr); sys.exit(4)'
        )]
        with patch.dict(os.environ, {'MPLBACKEND': 'module://matplotlib_inline.backend_inline'}):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    notebook.run_command(cmd, capture=True)
                self.assertEqual(error.exception.returncode, 4)
                self.assertEqual(os.environ['MPLBACKEND'], 'module://matplotlib_inline.backend_inline')
                self.assertEqual(notebook.run_command(
                    [sys.executable, '-c', 'print("spec.json")'], capture=True
                ).stdout, 'spec.json\n')
                notebook.run_command([sys.executable, '-c', 'print("training progress")'])
        self.assertIn('child traceback detail', stderr.getvalue())
        self.assertIn('Agg', stderr.getvalue())
        self.assertEqual(stdout.getvalue(), 'training progress\n')

    def test_kaggle_bootstrap_checks_imports_before_marking_and_reuses_suffixes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            requirements = root / 'requirements.txt'
            requirements.write_text('six==1.17.0\n')
            runtime = root / 'yourtts-env'
            runtime.mkdir()
            (runtime / 'keep.txt').write_text('partially initialized environment')
            probe_ok = False
            unusable = set()

            def run(command, **kwargs):
                if command[1] == 'venv':
                    binary = Path(command[-1]) / 'bin' / 'python'
                    binary.parent.mkdir()
                    binary.touch()
                if command[-2:] == ['preflight', 'cpu']:
                    if not probe_ok or Path(command[0]) in unusable:
                        raise subprocess.CalledProcessError(1, command)
                    return subprocess.CompletedProcess(command, 0, json.dumps({
                        'python': '3.12.16', 'cuda': '12.4',
                        'torch': '2.6.0+cu124', 'torchaudio': '2.6.0+cu124',
                    }))
                return subprocess.CompletedProcess(command, 0)

            with patch.object(notebook, '_uv_executable', return_value='uv'), \
                 patch.object(notebook, 'run_command', side_effect=run) as commands:
                with self.assertRaises(subprocess.CalledProcessError):
                    notebook.kaggle_python(requirements, runtime)
                incomplete = root / 'yourtts-env-1'
                self.assertTrue((incomplete / 'bin' / 'python').is_file())
                self.assertFalse((incomplete / notebook.RUNTIME_MARKER).exists())
                self.assertEqual((runtime / 'keep.txt').read_text(), 'partially initialized environment')

                probe_ok = True
                installed = notebook.kaggle_python(requirements, runtime)
                self.assertEqual(installed, root / 'yourtts-env-2/bin/python')
                marker = installed.parents[1] / notebook.RUNTIME_MARKER
                self.assertTrue(marker.is_file())
                commands.reset_mock()
                self.assertEqual(notebook.kaggle_python(requirements, runtime), installed)
                self.assertEqual([call.args[0][1] for call in commands.call_args_list], ['pip', '-m'])
                self.assertEqual(commands.call_args_list[0].args[0][2], 'check')

                unusable.add(installed)
                replacement = notebook.kaggle_python(requirements, runtime)
                self.assertEqual(replacement, root / 'yourtts-env-3/bin/python')
                self.assertTrue(marker.is_file())

                requirements.write_text('six==1.17.0\n# requirements changed\n')
                changed = notebook.kaggle_python(requirements, runtime)
                self.assertEqual(changed, root / 'yourtts-env-4/bin/python')
                self.assertNotEqual((changed.parents[1] / notebook.RUNTIME_MARKER).read_text(),
                                    marker.read_text())

    def test_kaggle_selects_two_or_one_gpus_and_rejects_missing_accelerator(self):
        mask = gpu_request('auto', None, kaggle=True)
        self.assertEqual(resolve_devices('auto', mask, 2, kaggle=True), '0,1')
        self.assertEqual(resolve_devices('auto', mask, 1, kaggle=True), '0')
        self.assertEqual(resolve_devices('cpu', '', 0, kaggle=False), 'cpu')
        with self.assertRaisesRegex(RuntimeError, 'Kaggle Session options'):
            resolve_devices('auto', mask, 0, kaggle=True)
        with self.assertRaisesRegex(RuntimeError, 'Requested GPUs'):
            resolve_devices('0,1', mask, 1, kaggle=True)
        self.assertEqual(gpu_request('auto', '4,7,1', kaggle=False), '4,7')

    def test_smoke_prepares_bounded_data_and_cannot_be_used_as_full_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg = dict(
                mode='smoke', data_root=str(Path(temporary) / 'prepared'), local_dirs={},
                source_limit_per_split=2, revisions={'bn': 'one', 'en': 'two'},
                audio={'sample_rate': 22050},
            )
            sources = {
                lang: {split: [row(lang, freq + offset) for offset in range(4)]
                       for split, freq in [('train', base), ('validation', base + 10)]}
                for lang, base in [('bn', 200), ('en', 300)]
            }
            provenance = {lang: {'revision': revision} for lang, revision in cfg['revisions'].items()}
            with patch('source.config.run_spec.open_sources', return_value=(sources, provenance)):
                manifest = prepare_data(cfg)
            self.assertEqual(set(manifest['report']['rows_seen'].values()), {2})
            self.assertEqual(manifest['provenance']['bn']['source_limit_per_split'], 2)
            self.assertTrue((Path(cfg['data_root']) / 'manifest.json').is_file())
            with self.assertRaisesRegex(ValueError, 'complete corpus'):
                prepare_data(dict(cfg, mode='full'))

    def test_backup_restores_writable_run_and_rejects_unexpected_members(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / 'input' / 'old-run'
            source.mkdir(parents=True)
            for name in RUN_FILES:
                (source / name).write_text('{}')
            checkpoint = source / 'checkpoint_20.pth'
            checkpoint.write_bytes(b'checkpoint-fixture')
            archive = export_run(source, checkpoint, base / 'backup.zip')
            restored = stage_resume(archive, base / 'working')
            self.assertEqual((restored / checkpoint.name).read_bytes(), checkpoint.read_bytes())
            self.assertEqual(stage_resume(source, base / 'working').name, 'old-run')
            self.assertEqual(stage_resume(restored, base / 'working'), restored)
            with ZipFile(base / 'invalid.zip', 'w') as invalid:
                invalid.writestr('../config.json', '{}')
            with self.assertRaisesRegex(ValueError, 'Unexpected'):
                stage_resume(base / 'invalid.zip', base / 'working')
