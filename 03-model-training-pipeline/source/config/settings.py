"""Load editable settings and keep new runtime writes outside the legacy workspace."""
from pathlib import Path

import yaml

# In an editable install this is stage 3. Notebook exports use their flat root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name('train.yml')


def load_settings(path=DEFAULT_CONFIG):
    path = Path(path).expanduser().resolve(strict=True)
    defaults = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding='utf-8'))
    if path == DEFAULT_CONFIG:
        return defaults
    overrides = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(overrides, dict):
        raise ValueError('The YAML configuration must be a mapping')
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
    if 'wandb' in overrides:
        if not isinstance(overrides['wandb'], dict):
            raise ValueError('wandb must be a mapping')
        overrides['wandb'] = {**defaults['wandb'], **overrides['wandb']}
    return {**defaults, **overrides}


def project_path(path):
    return (PROJECT_ROOT / Path(path).expanduser()).resolve()


def runtime_output_path(path):
    resolved = project_path(path)
    if (resolved.is_relative_to((PROJECT_ROOT / '.vits').resolve())
            or any(part.name == '.vits' for part in (resolved, *resolved.parents))):
        raise ValueError(f'Choose an output path outside the legacy .vits directory: {resolved}')
    return resolved
