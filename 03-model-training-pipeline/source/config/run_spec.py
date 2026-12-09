"""Write a training run specification for the tmux launcher."""
import argparse
import uuid
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from data_pipeline.pipeline import BASE_CHARS, HOP, RATE, read_json, write_json
from source.config.settings import DEFAULT_CONFIG, load_settings, project_path, runtime_output_path
from source.core.training_session import dataset_provenance, manifest_fingerprint


def build_spec(settings):
    mode, init_mode = settings['mode'], settings['init_mode']
    if mode not in {'full', 'smoke'} or init_mode not in {'scratch', 'transfer', 'resume'}:
        raise ValueError('Choose a valid mode and init_mode')
    resume_dir, checkpoint_path = settings['resume_dir'], settings['checkpoint_path'] or ''
    if (init_mode == 'resume') != bool(resume_dir) or (checkpoint_path and init_mode != 'resume'):
        raise ValueError('Set resume_dir and optionally checkpoint_path only in resume mode')
    for key in ('epochs_per_session', 'save_every_n_epochs', 'keep_last_n_checkpoints', 'batch_size', 'eval_batch_size'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    steps, workers = settings['steps_per_epoch'], settings['workers']
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError('steps_per_epoch must be null or a positive integer')
    if type(workers) is not int or workers < 0:
        raise ValueError('workers must be a nonnegative integer')
    if settings['wandb']['mode'] not in {'disabled', 'offline', 'online'}:
        raise ValueError('wandb.mode must be disabled, offline, or online')

    data_root = project_path(settings['data_root'])
    output_dir = runtime_output_path(settings['output_dir'])
    manifest = read_json(data_root / 'manifest.json')
    extra_chars = settings['extra_chars']
    unknown = set(manifest['character_counts']) - set(BASE_CHARS + extra_chars)
    if unknown:
        raise ValueError(f'Unapproved dataset characters: {sorted(unknown)!r}')

    session_id = uuid.uuid4().hex[:12]
    smoke = mode == 'smoke'
    fingerprint = manifest_fingerprint(manifest)
    if init_mode == 'resume':
        previous = project_path(resume_dir)
        saved = read_json(previous / 'run_spec.json')
        if dataset_provenance(saved['provenance']) != dataset_provenance(manifest['provenance']):
            raise ValueError('Dataset provenance differs from the saved experiment')
        if saved.get('manifest_fingerprint') not in (None, fingerprint):
            raise ValueError('Prepared sample order or content differs from the saved experiment')
        saved_mode = saved.get('mode', 'smoke' if saved['limit_train'] is not None else 'full')
        if mode != saved_mode or extra_chars != saved['extra_chars']:
            raise ValueError('Resume requires the saved mode and character inventory')
        spec = {key: saved[key] for key in (
            'run_name', 'extra_chars', 'seed', 'base_repo', 'base_revision',
            'limit_train', 'limit_eval', 'batch_size', 'eval_batch_size', 'lr_gen', 'lr_disc',
            'mixed_precision', 'print_step',
        )}
        spec.update(expected_world_size=saved.get('world_size'), resume_dir=str(previous),
                    checkpoint_path=str(Path(checkpoint_path).expanduser()) if checkpoint_path else '')
    else:
        base_checkpoint, base_sha = '', None
        base_repo = settings['base_repo']
        if init_mode == 'transfer':
            base_sha = HfApi().model_info(base_repo, revision=settings['base_revision']).sha
            base_checkpoint = hf_hub_download(base_repo, 'model_file.pth', revision=base_sha, token=False)
            base_config = read_json(hf_hub_download(base_repo, 'config.json', revision=base_sha, token=False))
            if base_config['audio']['sample_rate'] != RATE or base_config['audio']['hop_length'] != HOP:
                raise ValueError('Base checkpoint audio configuration is incompatible')
        spec = dict(
            run_name=f'vits_{mode}_{session_id}', extra_chars=extra_chars, seed=settings['seed'],
            base_repo=base_repo, base_revision=base_sha, base_checkpoint=base_checkpoint,
            trust_base_pickle=settings['trust_base_pickle'], limit_train=256 if smoke else None,
            limit_eval=32 if smoke else None, batch_size=4 if smoke else settings['batch_size'],
            eval_batch_size=4 if smoke else settings['eval_batch_size'], lr_gen=settings['lr_gen'],
            lr_disc=settings['lr_disc'], mixed_precision=settings['mixed_precision'], print_step=10 if smoke else 50,
        )
    spec.update(
        mode=mode, init_mode=init_mode, gpu_ids=settings['gpu_ids'], session_id=session_id,
        provenance=manifest['provenance'], manifest_fingerprint=fingerprint,
        data_root=str(data_root), output_dir=str(output_dir), workers=workers,
        epochs_per_session=settings['epochs_per_session'], steps_per_epoch=steps,
        save_every_n_epochs=settings['save_every_n_epochs'],
        keep_last_n_checkpoints=settings['keep_last_n_checkpoints'], wandb=settings['wandb'],
    )
    return spec


def write_run_spec(settings):
    spec = build_spec(settings)
    path = runtime_output_path(Path(spec['output_dir']) / '.experiments' / spec['session_id'] / 'run_spec.json')
    write_json(path, spec)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--approve-data', action='store_true', help='Confirm you reviewed the dataset audit')
    args = parser.parse_args()
    if not args.approve_data:
        parser.error('Review the data reports, then pass --approve-data')
    print(write_run_spec(load_settings(args.config)))


if __name__ == '__main__':
    main()
