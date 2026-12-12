"""Prepare data and d-vectors before launching isolated training workers."""
import argparse
import os
import uuid
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.pipeline import BASE_CHARS, open_sources, prepare, read_json, select_samples, write_json
from data_pipeline.vectors import prepare_vectors
from source.config.settings import DEFAULT_CONFIG, load_settings
from source.core.training_session import dataset_provenance, manifest_fingerprint


def prepare_data(cfg):
    root = Path(cfg['data_root'])
    manifest_path = root / 'manifest.json'
    limit = cfg.get('source_limit_per_split')
    if not manifest_path.is_file():
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise ValueError('For acquisition choose an empty data_root or supply a complete manifest')
        sources, provenance = open_sources(os.getenv('HF_TOKEN'), cfg['local_dirs'], cfg['revisions'])
        if limit:
            sources = {
                lang: {split: islice(rows, limit) for split, rows in splits.items()}
                for lang, splits in sources.items()
            }
            provenance = {lang: {**source, 'source_limit_per_split': limit} for lang, source in provenance.items()}
        root.parent.mkdir(parents=True, exist_ok=True)
        # Publish a complete cache once. Interrupted preparation leaves the target available for retry.
        with TemporaryDirectory(prefix='.prepare-yourtts-', dir=root.parent) as temporary:
            prepared = Path(temporary) / 'data'
            prepare(prepared, sources, provenance)
            prepared.replace(root)
    manifest = read_json(manifest_path)
    if manifest['rate'] != cfg['audio']['sample_rate']:
        raise ValueError('Configured model rate must match the prepared WAVs')
    for lang, revision in cfg['revisions'].items():
        source = manifest['provenance'][lang]
        if 'revision' in source and source['revision'] != revision:
            raise ValueError(f'Unexpected {lang} dataset revision')
        if cfg['mode'] == 'full' and source.get('source_limit_per_split'):
            raise ValueError('Full training needs a complete corpus. Set data_root to a full prepared manifest or an empty directory.')
    return manifest


def write_run_spec(cfg):
    manifest = prepare_data(cfg)
    train, valid = select_samples(manifest, cfg['data_root'], cfg['limit_train'], cfg['limit_eval'], cfg['seed'])
    missing_chars = set(''.join(row['text'] for row in train + valid)) - set(BASE_CHARS + cfg['extra_chars'])
    if missing_chars:
        raise ValueError(f'Unsupported characters {sorted(missing_chars)!r}. Review the data audit and config.yml extra_chars.')
    workers = 1 if cfg['gpu_ids'] == 'cpu' else len(cfg['gpu_ids'].split(','))
    if min(len(train) / cfg['batch_size'], len(valid) / cfg['eval_batch_size']) < workers:
        raise ValueError('The selected split is too small for the configured global batch sizes')
    path, digest = prepare_vectors(train + valid, cfg)
    session = uuid.uuid4().hex[:12]
    spec = dict(cfg, session_id=session, run_name=f'yourtts_{cfg["mode"]}_{session}',
                print_step=10 if cfg['mode'] == 'smoke' else 50, d_vector_file=path, d_vector_sha256=digest,
                provenance=manifest['provenance'], manifest_fingerprint=manifest_fingerprint(manifest))
    if cfg['init_mode'] == 'resume':
        previous = read_json(Path(cfg['resume_dir']) / 'run_spec.json')
        for key in ('mode','model','audio','seed','extra_chars','manifest_fingerprint','d_vector_sha256',
                    'batch_size','eval_batch_size','limit_train','limit_eval','mixed_precision','lr_gen','lr_disc'):
            if spec[key] != previous[key]:
                raise ValueError(f'Resume mismatch in {key}')
        if dataset_provenance(previous['provenance']) != dataset_provenance(spec['provenance']):
            raise ValueError('Prepared dataset provenance differs from the previous run')
        spec.update(run_name=previous['run_name'], expected_world_size=previous['world_size'])
    output = Path(cfg['output_dir']) / '.experiments' / session / 'run_spec.json'
    write_json(output, spec)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--prepare-only', action='store_true', help='Prepare and report on data before extracting vectors')
    args = parser.parse_args()
    cfg = load_settings(args.config)
    if args.prepare_only:
        import json

        manifest = prepare_data(cfg)
        print(json.dumps(manifest['report'], indent=2))
    else:
        print(write_run_spec(cfg))
