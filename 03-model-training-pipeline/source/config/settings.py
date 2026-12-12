"""Load the authoritative YAML and resolve paths from the project root."""
import math
import os
import shlex
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent
STAGE = CONFIG_DIR.parents[1]
PROJECT_ROOT = STAGE.parent if STAGE.name == '03-model-training-pipeline' else STAGE
DEFAULT_CONFIG = CONFIG_DIR / 'config.yml'

PATHS = ('data_root', 'output_dir', 'asset_root', 'resume_dir', 'transfer_dir')
OVERRIDES = (*PATHS, 'gpu_ids', 'mode', 'init_mode', 'checkpoint_path')
POSITIVE_INTS = ('batch_size', 'eval_batch_size', 'epochs_per_session',
                 'save_every_n_epochs', 'keep_last_n_checkpoints')


def project_path(path):
    return (PROJECT_ROOT / Path(path).expanduser()).resolve()


def runtime_output_path(path):
    path = project_path(path)
    if any(part in {'.vits', '.vits_project'} for part in path.parts):
        raise ValueError(f'Choose a YourTTS output path outside VITS runtime directories: {path}')
    return path


def load_env():
    env_file = project_path(os.environ.get('YOURTTS_ENV_FILE', '.env'))
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, separator, value = line.strip().removeprefix('export ').partition('=')
            key = key.strip()
            if separator and key in ('HF_TOKEN', 'WANDB_API_KEY') and key not in os.environ:
                try:
                    parsed = shlex.split(value, comments=True)
                except ValueError:
                    raise ValueError(f'Invalid value for {key} in .env') from None
                if value.strip() and (len(parsed) != 1 or not parsed[0]):
                    raise ValueError(f'Invalid value for {key} in .env')
                if parsed:
                    os.environ[key] = parsed[0]


def load_settings(path=DEFAULT_CONFIG):
    load_env()
    path = project_path(path)
    legacy_config = PROJECT_ROOT / 'config.yml'
    # Older notebook exports put their editable settings at the project root.
    if path == DEFAULT_CONFIG and not path.exists() and legacy_config.is_file():
        path = legacy_config
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError('Expected a YAML mapping')
    for key in OVERRIDES:
        cfg[key] = os.getenv('YOURTTS_' + key.upper(), cfg.get(key))
    if cfg['mode'] not in ('smoke', 'full') or cfg['init_mode'] not in ('scratch', 'resume', 'transfer'):
        raise ValueError('Choose smoke/full and scratch/transfer/resume')
    if (cfg['init_mode'] == 'resume') != bool(cfg['resume_dir']) or (cfg['checkpoint_path'] and not cfg['resume_dir']):
        raise ValueError('Resume requires a previous run directory')
    if cfg['init_mode'] == 'transfer' and not cfg['transfer_dir']:
        raise ValueError('Set transfer_dir to the extracted YourTTS release')
    if cfg['mode'] == 'smoke':
        smoke = cfg.get('smoke')
        keys = {'epochs_per_session', 'steps_per_epoch', 'batch_size', 'eval_batch_size',
                'limit_train', 'limit_eval', 'workers'}
        if not isinstance(smoke, dict) or smoke.keys() != keys:
            raise ValueError(f'Smoke profile must define {sorted(keys)}')
        cfg.update(smoke)
    else:
        cfg.update(limit_train=None, limit_eval=None)
    for key in (*POSITIVE_INTS, 'seed', 'workers', 'limit_train', 'limit_eval', 'steps_per_epoch'):
        value = cfg.get(key)
        if key in {'limit_train', 'limit_eval', 'steps_per_epoch'} and value is None:
            continue
        minimum = 0 if key in ('seed', 'workers') else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f'{key} must be an integer at least {minimum}')
    rows = os.environ.get('YOURTTS_SMOKE_SOURCE_ROWS')
    if rows is not None:
        if not rows.isascii() or not rows.isdigit() or int(rows) < 1 or cfg['mode'] != 'smoke':
            raise ValueError('YOURTTS_SMOKE_SOURCE_ROWS requires a positive integer and smoke mode')
        cfg['source_limit_per_split'] = int(rows)
    for key in ('epochs_per_session', 'steps_per_epoch', 'keep_last_n_checkpoints'):
        override = os.environ.get('YOURTTS_' + key.upper())
        if override is not None:
            if not override.isascii() or not override.isdigit() or int(override) < 1:
                raise ValueError(f'YOURTTS_{key.upper()} must be a positive integer')
            cfg[key] = int(override)
    cfg['vector_device'] = os.getenv('YOURTTS_VECTOR_DEVICE', 'cpu')
    if cfg['vector_device'] not in ('cpu', 'cuda') or (cfg['vector_device'] == 'cuda' and cfg['gpu_ids'] == 'cpu'):
        raise ValueError('Use cpu or cuda for speaker vectors. CUDA requires a selected GPU.')
    logging = cfg.get('wandb')
    if not isinstance(logging, dict) or not logging.get('project'):
        raise ValueError('Set wandb.project and wandb.mode')
    logging['mode'] = os.getenv('YOURTTS_WANDB_MODE', logging.get('mode'))
    if logging['mode'] not in ('disabled', 'offline', 'online'):
        raise ValueError('wandb.mode must be disabled, offline, or online')
    if type(cfg.get('mixed_precision')) is not bool:
        raise ValueError('mixed_precision must be true or false')
    if cfg['gpu_ids'] == 'cpu':
        cfg['mixed_precision'] = False
    else:
        gpu_indices(cfg['gpu_ids'])
    for key in PATHS:
        value = cfg[key]
        if not value and key not in ('resume_dir', 'transfer_dir'):
            raise ValueError(f'Set {key} to a directory path')
        if value:
            if not isinstance(value, str):
                raise ValueError(f'{key} must be a directory path')
            resolve = runtime_output_path if key in ('asset_root', 'output_dir', 'resume_dir') else project_path
            cfg[key] = str(resolve(value))
    if not isinstance(cfg.get('local_dirs'), dict):
        raise ValueError('local_dirs must map languages to Parquet directories')
    for language in ('bn', 'en'):
        if directory := os.environ.get(f'YOURTTS_{language.upper()}_PARQUET'):
            cfg['local_dirs'][language] = directory
    cfg['local_dirs'] = {key: str(project_path(value)) for key, value in cfg['local_dirs'].items()}
    if not isinstance(cfg.get('revisions'), dict) or cfg['revisions'].keys() != {'bn', 'en'}:
        raise ValueError('revisions must pin both bn and en sources')
    if cfg.get('model', {}).get('d_vector_dim') != 512:
        raise ValueError('The pinned speaker encoder produces 512-dimensional d-vectors')
    audio = cfg.get('audio', {})
    if (audio.get('sample_rate'), audio.get('hop_length'), audio.get('fft_size')) != (22050, 256, 1024):
        raise ValueError('The prepared pipeline requires 22,050 Hz, hop length 256 and FFT size 1024')
    for key in ('lr_gen', 'lr_disc'):
        value = cfg.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be a positive learning rate')
    data = Path(cfg['data_root'])
    for key in ('asset_root', 'output_dir', 'resume_dir'):
        if cfg[key] and Path(cfg[key]).is_relative_to(data):
            raise ValueError(f'{key} must be outside the prepared data')
    return cfg


def gpu_indices(value):
    devices = value.split(',') if isinstance(value, str) else []
    if len(devices) not in (1, 2) or not all(index.isascii() and index.isdigit() for index in devices):
        raise ValueError('gpu_ids must be cpu or one or two comma-separated GPU indices')
    devices = [str(int(index)) for index in devices]
    if len(set(devices)) != len(devices):
        raise ValueError('Choose distinct GPU indices')
    return devices
