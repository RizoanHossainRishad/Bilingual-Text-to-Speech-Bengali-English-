"""Helpers for a standalone notebook runtime and run backups."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from contextlib import nullcontext
from hashlib import sha256
from importlib import import_module
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import ZipFile

KAGGLE_PYTHON = '3.12'
TORCH_WHEELS = ('torch==2.6.0', 'torchaudio==2.6.0')
TORCH_INDEX = 'https://download.pytorch.org/whl/cu124'
RUNTIME_MARKER = '.yourtts-requirements'
RUN_FILES = ('config.json', 'run_spec.json', 'speaker_map.json', 'language_map.json',
             'vocabulary.json', 'speaker_vectors.json')
OPTIONAL_RUN_FILES = ('best_model.pth', 'data_report.json', 'transfer_report.json')


def run_command(command, *, cwd=None, overrides=None, capture=False):
    """Forward child output to the notebook and optionally return structured stdout."""
    env = {**os.environ, **(overrides or {}), 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg'}
    # Structured stdout goes to a file so stderr can be streamed without a pipe deadlock.
    with (TemporaryFile(mode='w+', encoding='utf-8') if capture else nullcontext()) as output:
        with subprocess.Popen(
            command, cwd=cwd, env=env, text=True, errors='replace', start_new_session=True,
            stdout=output if capture else subprocess.PIPE,
            stderr=subprocess.PIPE if capture else subprocess.STDOUT,
        ) as process:
            stream, display = (process.stderr, sys.stderr) if capture else (process.stdout, sys.stdout)
            while True:
                try:
                    for line in stream:
                        print(line, end='', file=display, flush=True)
                    status = process.wait()
                    break
                except KeyboardInterrupt:
                    process.send_signal(signal.SIGINT)
        stdout = None
        if output is not None:
            output.seek(0)
            stdout = output.read()
            if status and stdout:
                print(stdout, end='', file=sys.stderr, flush=True)
    result = subprocess.CompletedProcess(command, status, stdout)
    result.check_returncode()
    return result


def _uv_executable(tool_dir):
    bin_dir = str(tool_dir / 'bin')
    uv = shutil.which('uv') or shutil.which('uv', path=bin_dir)
    if uv is None:
        run_command([sys.executable, '-m', 'pip', 'install', '--target', str(tool_dir), 'uv'])
        uv = shutil.which('uv', path=bin_dir)
    if uv is None:
        raise RuntimeError(f'uv installation did not create an executable in {bin_dir}')
    return uv


def _check_kaggle_runtime(uv, python, project, uv_env):
    run_command([uv, 'pip', 'check', '--python', str(python)], overrides=uv_env)
    # Keep hardware discovery separate. A complete environment can be checked without a GPU.
    probe = run_command(
        [str(python), '-m', 'source.adapters.notebook', 'preflight', 'cpu'],
        cwd=project, capture=True,
    )
    versions = json.loads(probe.stdout.strip().rsplit('\n', 1)[-1])
    expected = dict(pin.split('==') for pin in TORCH_WHEELS)
    cuda_tag = TORCH_INDEX.rsplit('/', 1)[-1]
    if (not isinstance(versions, dict)
            or not versions.get('python', '').startswith(f'{KAGGLE_PYTHON}.')
            or f"cu{str(versions.get('cuda')).replace('.', '')}" != cuda_tag
            or any(versions.get(package, '').split('+', 1)[0] != version
                   for package, version in expected.items())):
        raise ValueError(f'Unexpected Kaggle Python or PyTorch runtime versions: {versions}')


def kaggle_python(requirements, directory):
    """Find or build a validated, session-local uv environment for Kaggle."""
    requirements, directory = Path(requirements).resolve(), Path(directory).absolute()
    pins = json.dumps([KAGGLE_PYTHON, TORCH_WHEELS, TORCH_INDEX]).encode()
    fingerprint = sha256(pins + requirements.read_bytes()).hexdigest()
    directory.parent.mkdir(parents=True, exist_ok=True)
    uv_dir = directory.with_name(f'.{directory.name}-uv')
    uv = _uv_executable(uv_dir / 'tool')
    uv_env = {'UV_CACHE_DIR': str(uv_dir / 'cache'), 'UV_PYTHON_INSTALL_DIR': str(uv_dir / 'python')}

    prefix = f'{directory.name}-'
    suffixes = sorted(path for path in directory.parent.iterdir()
                      if path.name.startswith(prefix) and path.name[len(prefix):].isdecimal())
    for candidate in [directory, *suffixes]:
        python = candidate / 'bin' / 'python'
        marker = candidate / RUNTIME_MARKER
        if not python.is_file() or not marker.is_file():
            continue
        try:
            if marker.read_text() != fingerprint:
                continue
            _check_kaggle_runtime(uv, python, requirements.parent, uv_env)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f'Skipping unusable Kaggle runtime {candidate} ({exc})', flush=True)
            continue
        print(f'Using Kaggle runtime {candidate}', flush=True)
        return python

    # Reserve an unused path. Existing and partial environments are kept intact.
    for suffix in count():
        candidate = directory if suffix == 0 else directory.with_name(f'{prefix}{suffix}')
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        break

    print(f'Creating Kaggle runtime {candidate} with Python {KAGGLE_PYTHON}', flush=True)
    python = candidate / 'bin' / 'python'
    run_command([uv, 'python', 'install', KAGGLE_PYTHON], overrides=uv_env)
    run_command([uv, 'venv', '--managed-python', '--python', KAGGLE_PYTHON, str(candidate)],
                overrides=uv_env)
    pip = [uv, 'pip', 'install', '--python', str(python)]
    run_command([*pip, '--index-url', TORCH_INDEX, *TORCH_WHEELS], overrides=uv_env)
    run_command([*pip, '-r', str(requirements)], overrides=uv_env)
    _check_kaggle_runtime(uv, python, requirements.parent, uv_env)
    (candidate / RUNTIME_MARKER).write_text(fingerprint)
    return python


def gpu_request(selection, visible, kaggle):
    """Preserve a numeric CUDA visibility mask when auto-selecting devices."""
    if selection == 'cpu':
        return ''
    if selection != 'auto':
        devices = selection.split(',')
        if not 1 <= len(devices) <= 2 or any(not item.isascii() or not item.isdigit() for item in devices):
            raise ValueError('Set GPU_IDS to auto, cpu, or one or two numeric device IDs such as 0,1.')
        if len({int(item) for item in devices}) != len(devices):
            raise ValueError('Choose distinct GPU IDs.')
        return selection
    if visible is not None:
        devices = visible.split(',')[:2] if visible else []
        if any(not item.isascii() or not item.isdigit() for item in devices):
            raise ValueError('Auto GPU selection needs a numeric CUDA visibility mask. Set GPU_IDS explicitly.')
        return ','.join(devices)
    return '0,1' if kaggle else None


def resolve_devices(selection, mask, detected, kaggle):
    if selection == 'cpu':
        return 'cpu'
    if not detected:
        location = 'Select GPU T4 ×2 in Kaggle Session options' if kaggle else 'Check the CUDA runtime or select CPU'
        raise RuntimeError(f'No CUDA GPU passed preflight. {location}, then rerun setup.')
    if selection != 'auto' and detected != len(mask.split(',')):
        raise RuntimeError(f'Requested GPUs {mask}, but CUDA detected {detected}. Check the GPU selection.')
    return ','.join((mask.split(',') if mask else [str(i) for i in range(detected)])[:min(detected, 2)])


def _checkpoint_name(name):
    return name.startswith('checkpoint_') and name.endswith('.pth') and name[11:-4].isascii() and name[11:-4].isdigit()


def _run_member(name):
    return name in (*RUN_FILES, *OPTIONAL_RUN_FILES) or _checkpoint_name(name)


def stage_resume(source, root):
    """Copy a read-only attached run or unpack a notebook backup into writable storage."""
    source = Path(source).expanduser().resolve(strict=True)
    root = Path(root).resolve()
    if source.is_dir() and source.is_relative_to(root):
        return source
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.resume-', dir=root) as temporary:
        run = Path(temporary) / source.stem
        run.mkdir()
        if source.is_dir():
            for path in source.iterdir():
                if _run_member(path.name) and path.is_file():
                    shutil.copyfile(path, run / path.name)
        else:
            with ZipFile(source) as archive:
                for entry in archive.infolist():
                    if entry.is_dir():
                        continue
                    name = Path(entry.filename)
                    if name.name != entry.filename or not _run_member(name.name) or (run / name).exists():
                        raise ValueError(f'Unexpected run backup member {entry.filename!r}')
                    with archive.open(entry) as payload, (run / name).open('wb') as output:
                        shutil.copyfileobj(payload, output)
        _require_run(run)
        destination = root / source.stem
        counter = 1
        while destination.exists():
            destination = root / f'{source.stem}-{counter}'
            counter += 1
        run.rename(destination)
    return destination


def _require_run(run):
    for name in RUN_FILES:
        if not (run / name).is_file():
            raise ValueError(f'Run is missing {name}. Choose a YourTTS run directory or notebook backup.')
    if not any(_checkpoint_name(path.name) and path.is_file() for path in run.iterdir()):
        raise ValueError('Run has no regular training checkpoint for resume.')


def export_run(run, checkpoint, target):
    """Export the latest valid regular checkpoint and inference metadata."""
    run, checkpoint, target = Path(run).resolve(), Path(checkpoint).resolve(), Path(target)
    _require_run(run)
    if checkpoint.parent != run or not _checkpoint_name(checkpoint.name):
        raise ValueError('Choose a regular checkpoint in the selected run.')
    files = [run / name for name in (*RUN_FILES, *OPTIONAL_RUN_FILES) if (run / name).is_file()]
    files.append(checkpoint)
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < sum(file.stat().st_size for file in files) + 1024**2:
        raise OSError('Insufficient free storage for a resume ZIP. Keep the run directory as a Kaggle output.')
    with TemporaryDirectory(prefix='.backup-', dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        with ZipFile(staged, 'w') as archive:
            for file in files:
                archive.write(file, arcname=file.name)
        staged.replace(target)
    return target


def preflight(root, selection):
    """Run in the training Python after setting CUDA visibility."""
    import torch
    import torchaudio
    for module in ('six', 'datasets', 'soundfile', 'yaml', 'TTS.tts.models.vits', 'trainer'):
        import_module(module)

    devices = []
    if selection != 'cpu' and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            # Exercise a real CUDA dispatch, with only a single-element tensor.
            torch.ones(1, device=f'cuda:{i}').add_(1).cpu()
            devices.append(torch.cuda.get_device_name(i))
    return {'python': sys.version.split()[0], 'torch': torch.__version__,
            'torchaudio': torchaudio.__version__, 'cuda': torch.version.cuda,
            'devices': devices, 'free_gib': round(shutil.disk_usage(root).free / 2**30, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    probe = commands.add_parser('preflight', help='Check the selected training runtime')
    probe.add_argument('selection')
    backup = commands.add_parser('backup', help='Export the latest valid checkpoint to a resume ZIP')
    backup.add_argument('run', type=Path)
    backup.add_argument('target', type=Path)
    backup.add_argument('--amp', action='store_true', help='Require mixed-precision state')
    args = parser.parse_args()
    if args.command == 'preflight':
        print(json.dumps(preflight(Path.cwd(), args.selection)))
        return

    from source.core.training_session import select_checkpoint

    checkpoint = select_checkpoint(args.run, use_amp=args.amp)
    print(export_run(args.run, checkpoint, args.target))


if __name__ == '__main__':
    main()
