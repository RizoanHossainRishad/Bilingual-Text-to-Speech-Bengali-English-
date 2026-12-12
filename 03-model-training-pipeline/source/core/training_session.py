"""Epoch boundaries, distributed batches, and strict VITS checkpoint restore."""
import hashlib
import json
import logging
import math
import random

import numpy as np
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, is_zipfile

import torch
from torch.utils.data import DataLoader, Sampler

from data_pipeline.pipeline import read_json

LOG = logging.getLogger('vits.session')
STATE_VERSION = 1
OPTIMIZER_NAMES = ('discriminator', 'generator')  # Vits.get_optimizer() order.
SCALER_KEYS = {'scale', 'growth_factor', 'backoff_factor', 'growth_interval', '_growth_tracker'}


def dataset_provenance(provenance):
    """Compare the same local shards after moving their parent directories."""
    result = {}
    for language, source in provenance.items():
        if 'local_files' in source:
            files = sorted(source['local_files'].items())
            result[language] = {'local_files': {
                split: [(Path(path).name, digest) for path, digest in files
                        if Path(path).name.startswith(f'{split}-')]
                for split in ('train', 'validation')
            }}
        else:
            result[language] = source
    return result


def manifest_fingerprint(manifest):
    """Bind sampler indices to the exact normalized rows across sessions."""
    digest = hashlib.sha256()
    for row in manifest['samples']:
        record = [row.get(key) for key in ('id', 'audio_unique_name', 'sha256', 'text', 'speaker_name', 'language', 'split', 'frames')]
        digest.update(json.dumps(record, ensure_ascii=False).encode('utf-8') + b'\n')
    return digest.hexdigest()


def numbered_checkpoints(run, prefix):
    candidates = []
    for path in Path(run).glob(f'{prefix}_*.pth'):
        step = path.stem.removeprefix(f'{prefix}_')
        if step.isdecimal() and path.is_file() and path.resolve().is_relative_to(Path(run).resolve()):
            candidates.append((int(step), path))
    return [path for _, path in sorted(candidates, reverse=True)]


def read_checkpoint(path, *, verify_archive=False):
    if verify_archive and is_zipfile(path):
        with ZipFile(path) as archive:
            if bad_member := archive.testzip():
                raise ValueError(f'Checkpoint ZIP member failed its checksum: {bad_member}')
    return torch.load(path, map_location='cpu', weights_only=True)


def require_full_state(state, *, use_amp):
    if not isinstance(state, dict):
        raise ValueError('Checkpoint payload is not a mapping')
    missing = []
    tensors, config = state.get('model'), state.get('config')
    if not isinstance(tensors, dict) or not tensors:
        missing.append('model weights')
    elif isinstance(config, dict) and config.get('model') == 'vits':
        for prefix, label in (('disc.', 'discriminator'), ('waveform_decoder.', 'generator')):
            if not any(name.startswith(prefix) for name in tensors):
                missing.append(f'{label} weights')
    if isinstance(config, dict) and config.get('use_d_vector_file') and not state.get('rank_rng'):
        missing.append('per-rank RNG state (choose a regular YourTTS checkpoint)')
    if not isinstance(config, dict):
        missing.append('model configuration')
    for key in ('step', 'epoch'):
        if type(state.get(key)) is not int or state[key] < 0:
            missing.append(f'valid {key} counter')
    for index, name in enumerate(OPTIMIZER_NAMES):
        optimizers = state.get('optimizer')
        optimizer = optimizers[index] if isinstance(optimizers, list) and len(optimizers) == 2 else None
        if (not isinstance(optimizer, dict) or not isinstance(optimizer.get('state'), dict)
                or not optimizer.get('param_groups')
                or any(not isinstance(group, dict) or not group.get('params') or 'lr' not in group
                       for group in optimizer['param_groups'])):
            missing.append(f'{name} optimizer')
        schedulers = state.get('scheduler')
        scheduler = schedulers[index] if isinstance(schedulers, list) and len(schedulers) == 2 else None
        if not isinstance(scheduler, dict) or not {'last_epoch', '_last_lr', 'base_lrs'}.issubset(scheduler):
            missing.append(f'{name} scheduler')
    scaler = state.get('scaler')
    if use_amp and (not isinstance(scaler, dict) or not SCALER_KEYS.issubset(scaler)):
        missing.append('AMP gradient scaler')
    if missing:
        raise ValueError('Missing or incomplete training state: ' + ', '.join(missing))
    if state.get('training_state_version') not in (None, STATE_VERSION):
        raise ValueError('Unsupported training checkpoint version')


def best_candidates(run):
    yield from numbered_checkpoints(run, 'best_model')
    alias = Path(run) / 'best_model.pth'
    if alias.is_file() and alias.resolve().is_relative_to(Path(run).resolve()):
        yield alias


def select_checkpoint(run, explicit='', *, use_amp):
    run = Path(run).expanduser().resolve(strict=True)
    if not run.is_dir():
        raise ValueError(f'Expected a run directory: {run}')
    if explicit:
        candidate = Path(explicit).expanduser()
        paths = [candidate if candidate.is_absolute() else run / candidate]
    else:
        paths = numbered_checkpoints(run, 'checkpoint')
    failures = []
    for path in paths:
        try:
            state = read_checkpoint(path, verify_archive=True)
            require_full_state(state, use_amp=use_amp)
            return path.resolve()
        except Exception as exc:
            failures.append(f'{path.name}: {exc}')
            if not explicit:
                LOG.warning('Skipping %s', failures[-1])
    detail = '\n'.join(failures) or 'No checkpoint files found.'
    raise ValueError(f'No valid full-state checkpoint in {run}.\n{detail}')


def checkpoint_progress(state, path):
    """Decode native Trainer 0.3.1 counters and the session checkpoint format."""
    step, epoch = state['step'], state['epoch']
    if state.get('training_state_version') == STATE_VERSION:
        return step, epoch
    if Path(path).name.startswith('best_model'):
        # The native best save runs after validation, with a zero-based epoch.
        return step, epoch + 1
    # Legacy step saves run after the update and before incrementing the counter.
    # An interrupt at that same step is indistinguishable from a periodic save.
    save_step = state['config'].get('save_step')
    periodic = type(save_step) is int and save_step > 0 and step > 0 and step % save_step == 0
    return step + int(periodic), epoch


def verify_id_maps(run, speakers, languages):
    if read_json(Path(run) / 'speaker_map.json') != speakers:
        raise ValueError('Speaker mapping differs from the saved experiment')
    if read_json(Path(run) / 'language_map.json') != languages:
        raise ValueError('Language mapping differs from the saved experiment')


def verify_model_state(model, tensors):
    expected = model.state_dict()
    if set(tensors) != set(expected):
        missing = sorted(set(expected) - set(tensors))
        extra = sorted(set(tensors) - set(expected))
        raise ValueError(f'Model tensor names differ. Missing: {missing[:4]}. Extra: {extra[:4]}.')
    for name, value in expected.items():
        tensor = tensors[name]
        if not isinstance(tensor, torch.Tensor) or tensor.shape != value.shape:
            raise ValueError(f'Model tensor shape differs for {name}')


def restore_training_state(trainer, state, path, additional_epochs):
    """Apply the state to the initialized Trainer without its permissive restore."""
    require_full_state(state, use_amp=trainer.use_amp_scaler)
    for name, optimizer, saved, scheduler, scheduler_state in zip(
        OPTIMIZER_NAMES, trainer.optimizer, state['optimizer'], trainer.scheduler, state['scheduler'], strict=True
    ):
        try:
            for current_group, saved_group in zip(optimizer.param_groups, saved['param_groups'], strict=True):
                for parameter, key in zip(current_group['params'], saved_group['params'], strict=True):
                    buffers = saved['state'].get(key, {})
                    for field in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                        if field in buffers and buffers[field].shape != parameter.shape:
                            raise ValueError(f'{field} shape differs')
                    if buffers and not {'step', 'exp_avg', 'exp_avg_sq'}.issubset(buffers):
                        raise ValueError('incomplete AdamW parameter state')
            if set(scheduler.state_dict()) != set(scheduler_state):
                raise ValueError('scheduler state fields differ')
            optimizer.load_state_dict(saved)
            scheduler.load_state_dict(scheduler_state)
            rates = [group['lr'] for group in optimizer.param_groups]
            if rates != [group['lr'] for group in saved['param_groups']] or rates != scheduler.get_last_lr():
                raise ValueError('optimizer and scheduler effective learning rates differ')
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f'Incompatible {name} optimizer or scheduler: {exc}') from exc
        if trainer.args.rank == 0:
            LOG.info('%s optimizer and scheduler restored. LR: %s', name.capitalize(), rates)
    if trainer.use_amp_scaler:
        trainer.scaler.load_state_dict(state['scaler'])
        if trainer.scaler.state_dict() != state['scaler']:
            raise RuntimeError('AMP scaler restore did not match the checkpoint')
    trainer.total_steps_done, trainer.epochs_done = checkpoint_progress(state, path)
    if trainer.config.epochs != trainer.epochs_done + additional_epochs:
        raise RuntimeError('Trainer target does not match restored epochs plus the session budget')
    if trainer.args.rank == 0:
        LOG.info('AMP scaler: %s', 'restored' if trainer.use_amp_scaler else 'disabled')
        LOG.info('Restored global step: %d. Completed epochs: %d. Additional epochs: %d. Target: %d.',
                 trainer.total_steps_done, trainer.epochs_done, additional_epochs, trainer.config.epochs)


def normalized_loss(loss):
    if isinstance(loss, dict) and {'eval_loss', 'train_loss'}.issubset(loss):
        return {key: None if value is None else float(value) for key, value in loss.items()
                if key in ('train_loss', 'eval_loss')}
    if isinstance(loss, (float, int)):
        return {'eval_loss': float(loss), 'train_loss': float('inf')}
    return None


def find_best_model(run, at_step=None):
    for path in best_candidates(run):
        try:
            state = read_checkpoint(path, verify_archive=True)
            if not isinstance(state.get('model'), dict) or not state['model']:
                raise ValueError('missing model weights')
            if at_step is None or state['step'] <= at_step:
                return path, normalized_loss(state.get('model_loss'))
        except Exception as exc:
            LOG.warning('Skipping best model %s: %s', path.name, exc)
    return None, None


def atomic_write(path, write):
    destination = Path(path)
    with NamedTemporaryFile(dir=destination.parent, prefix='.' + destination.name + '.', delete=False) as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def rng_state():
    algorithm, keys, pos, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=[algorithm, keys.tolist(), pos, gaussian, cached],
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    algorithm, keys, pos, gaussian, cached = state['numpy']
    np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


def save_training_checkpoint(trainer, completed_epochs, keep, save_checkpoint):
    """Use Trainer's serializer and retention after publishing the file atomically."""
    save_checkpoint(
        trainer.config, trainer.model, trainer.output_path,
        current_step=trainer.total_steps_done, epoch=completed_epochs,
        optimizer=trainer.optimizer, scheduler=trainer.scheduler,
        scaler=trainer.scaler if trainer.use_amp_scaler else None,
        best_loss=normalized_loss(trainer.best_loss), training_state_version=STATE_VERSION,
        rank_rng=getattr(trainer, "rank_rng", None), save_n_checkpoints=keep,
        save_func=lambda state, path: atomic_write(path, lambda tmp: torch.save(state, tmp)),
    )


def checkpoint_due(completed, target, interval, stop=False):
    return stop or completed == target or completed % interval == 0


class VirtualBatchSampler(Sampler):
    """One shared, shuffled stream of global batches partitioned by GPU rank."""

    def __init__(self, size, batch_size, steps, seed, rank, world_size):
        self.size = size
        self.batch_size = batch_size
        self.global_batch_size = batch_size * world_size
        if size < self.global_batch_size or steps < 1 or not 0 <= rank < world_size:
            raise ValueError('Virtual epochs require positive steps and a full global training batch')
        self.steps = steps
        self.seed = seed
        self.rank = rank
        self.start_step = 0
        self.batches_per_pass = math.ceil(size / self.global_batch_size)

    def __len__(self):
        return self.steps

    def __iter__(self):
        current_pass = None
        for step in range(self.start_step, self.start_step + self.steps):
            pass_index, batch = divmod(step, self.batches_per_pass)
            if pass_index != current_pass:
                rng = torch.Generator().manual_seed(self.seed + pass_index)
                order = torch.randperm(self.size, generator=rng).tolist()
                padding = self.batches_per_pass * self.global_batch_size - self.size
                order.extend(order[:padding])
                current_pass = pass_index
            start = batch * self.global_batch_size + self.rank * self.batch_size
            yield order[start:start + self.batch_size]


class StopAtBoundary(Exception):
    """A graceful stop requested by the launcher."""


class TrainingSession:
    def __init__(self, spec, stop_file, world_size, save_checkpoint):
        self.spec = spec
        self.stop_file = stop_file
        self.world_size = world_size
        self.save_checkpoint = save_checkpoint
        self.sampler = None
        self.start_step = None
        self.completed = 0

    def prepare_loader(self, trainer):
        native = trainer.train_loader
        steps = self.spec['steps_per_epoch']
        if steps is None:
            if hasattr(native.sampler, 'set_epoch'):
                native.sampler.set_epoch(trainer.epochs_done)
        else:
            if self.sampler is None:
                self.sampler = VirtualBatchSampler(
                    len(native.dataset), trainer.config.batch_size, steps,
                    self.spec['seed'], trainer.args.rank, self.world_size,
                )
                trainer.train_loader = DataLoader(
                    native.dataset, batch_sampler=self.sampler, collate_fn=native.collate_fn,
                    num_workers=native.num_workers, pin_memory=native.pin_memory,
                )
                if trainer.args.rank == 0:
                    LOG.info('Virtual epoch: %d batches per rank. Full pass: %d batches. '
                             'An epoch-based scheduler advances once per virtual epoch.',
                             steps, self.sampler.batches_per_pass)
            self.sampler.start_step = trainer.total_steps_done
        self.start_step = trainer.total_steps_done

    def finish_epoch(self, trainer):
        self.completed = trainer.epochs_done + 1  # Pinned Trainer still uses the zero-based index here.
        actual = trainer.total_steps_done - self.start_step
        if actual != len(trainer.train_loader):
            raise RuntimeError(f'Rank {trainer.args.rank} advanced {actual} steps for {len(trainer.train_loader)} batches')
        LOG.info('Rank %d completed epoch %d: %d batches, global step %d',
                 trainer.args.rank, self.completed, actual, trainer.total_steps_done)
        stop = trainer.args.rank == 0 and self.stop_file.is_file()
        if self.world_size > 1:
            flag = torch.tensor(int(stop), device=torch.device('cuda', trainer.args.rank))
            torch.distributed.broadcast(flag, src=0)
            stop = bool(flag.item())
        if checkpoint_due(self.completed, trainer.config.epochs, self.spec['save_every_n_epochs'], stop):
            states = [None] * self.world_size
            if self.world_size > 1:
                torch.distributed.all_gather_object(states, rng_state())
            else:
                states[0] = rng_state()
            if trainer.args.rank == 0:
                trainer.rank_rng = states
                save_training_checkpoint(trainer, self.completed, self.spec['keep_last_n_checkpoints'], self.save_checkpoint)
        if trainer.args.rank == 0 and hasattr(getattr(trainer, 'dashboard_logger', None), 'log_scalars'):
            saved = checkpoint_due(self.completed, trainer.config.epochs, self.spec['save_every_n_epochs'], stop)
            values = {'completed_epochs': self.completed, 'regular_checkpoint_saved': int(saved)}
            if torch.cuda.is_available():
                values['gpu_allocated_bytes'] = torch.cuda.memory_allocated()
            trainer.dashboard_logger.log_scalars('train_epoch', trainer.total_steps_done, values)
        if stop and self.completed < trainer.config.epochs:
            raise StopAtBoundary

    def carry_best(self, trainer, previous_run, step, state, checkpoint):
        if trainer.args.rank != 0:
            return
        path, loss = find_best_model(previous_run, at_step=step)
        saved = normalized_loss(state.get('best_loss'))
        if saved is None and loss is None and Path(checkpoint).name.startswith('best_model'):
            path, loss = Path(checkpoint), normalized_loss(state.get('model_loss'))
        best_loss = saved or loss
        if best_loss is not None:
            trainer.best_loss = best_loss
            LOG.info('Previous best loss restored: %s', best_loss)
        else:
            LOG.warning('Previous best loss could not be verified for this checkpoint')
        if path is not None and Path(previous_run).resolve() != Path(trainer.output_path).resolve():
            atomic_write(Path(trainer.output_path) / 'best_model.pth', lambda tmp: shutil.copyfile(path, tmp))


@torch.no_grad()
def average_gradients(optimizer, world_size):
    """Reduce scaled gradients before AMP checks for non-finite values."""
    groups = {}
    for group in optimizer.param_groups:
        for parameter in group['params']:
            if parameter.requires_grad:
                groups.setdefault((parameter.device, parameter.dtype), []).append(parameter)
    for parameters in groups.values():
        bucket = []
        total = 0
        for parameter in parameters:
            if bucket and total + parameter.numel() > 4_000_000:
                reduce_gradient_bucket(bucket, world_size)
                bucket = []
                total = 0
            bucket.append(parameter)
            total += parameter.numel()
        if bucket:
            reduce_gradient_bucket(bucket, world_size)


def reduce_gradient_bucket(parameters, world_size):
    reference = parameters[0]
    present = reference.new_tensor([parameter.grad is not None for parameter in parameters])
    flat = torch.cat([present, *(
        parameter.grad.reshape(-1) if parameter.grad is not None else torch.zeros_like(parameter).reshape(-1)
        for parameter in parameters
    )])
    torch.distributed.all_reduce(flat)
    # Preserve None for globally unused parameters so AdamW does not decay them.
    active = flat[:len(parameters)].tolist()
    gradients = flat[len(parameters):].div_(world_size).split([p.numel() for p in parameters])
    for parameter, gradient, used in zip(parameters, gradients, active, strict=True):
        if used and parameter.grad is None:
            parameter.grad = gradient.view_as(parameter).clone()
        elif used:
            parameter.grad.copy_(gradient.view_as(parameter))


def track_optimizer_steps(trainer):
    # Trainer 0.3.1 marks FP32 updates but omits successful AMP updates.
    def mark_step(index):
        def mark(_optimizer, _args, _kwargs):
            trainer._stepped_optimizers.add(index)
        return mark
    for index, optimizer in enumerate(trainer.optimizer):
        optimizer.register_step_post_hook(mark_step(index))
