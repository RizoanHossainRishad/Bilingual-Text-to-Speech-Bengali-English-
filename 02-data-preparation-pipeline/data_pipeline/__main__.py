"""Prepare a local dataset from private Hub repositories or Parquet shards."""
import argparse
import json
import os
import shlex
from pathlib import Path

from data_pipeline.pipeline import REPOS, open_sources, prepare
from source.config.settings import DEFAULT_CONFIG, load_settings, project_path, runtime_output_path


def get_token(local_dirs):
    if REPOS.keys() <= local_dirs.keys():
        return None
    env_file = Path(os.environ.get('VITS_ENV_FILE', '~/.config/vits/.env')).expanduser()
    if env_file.is_file():
        for line in env_file.read_text(encoding='utf-8').splitlines():
            key, sep, value = line.strip().removeprefix('export ').partition('=')
            if sep and key.strip() == 'HF_TOKEN':
                try:
                    fields = shlex.split(value, comments=True)
                except ValueError:
                    fields = []
                if len(fields) != 1 or not fields[0]:
                    raise ValueError(f'Set a valid, nonempty HF_TOKEN in {env_file}')
                return fields[0]
    if token := os.environ.get('HF_TOKEN', '').strip():
        return token
    raise ValueError(f'Set HF_TOKEN in {env_file} or supply local Parquet files for both languages')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    args = parser.parse_args()
    settings = load_settings(args.config)
    root = runtime_output_path(settings['data_root'])
    local_dirs = {lang: project_path(path) for lang, path in settings['local_dirs'].items()}
    token = get_token(local_dirs)
    sources, provenance = open_sources(token, local_dirs, settings['revisions'])
    manifest = prepare(root, sources, provenance)
    print(json.dumps(manifest['report'], indent=2))
    print(f'Reports: {root}')


if __name__ == '__main__':
    main()
