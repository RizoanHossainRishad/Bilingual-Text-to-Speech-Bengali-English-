"""Build and train the bilingual VITS model. Run as a subprocess, not a notebook cell."""
import argparse
import json
import logging
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from trainer import Trainer, TrainerArgs
from trainer.io import save_checkpoint
from TTS.tts.configs.shared_configs import BaseDatasetConfig, CharactersConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits, VitsArgs, VitsAudioConfig
from TTS.tts.utils.speakers import SpeakerManager
from data_pipeline.pipeline import RATE, BASE_CHARS, read_json, write_json, select_samples
from source.adapters.wandb_logging import wandb_metrics
from source.config.settings import runtime_output_path
from source.core.model import load_weights, make_model
from source.core.training_session import (
    StopAtBoundary, TrainingSession, average_gradients, checkpoint_progress, manifest_fingerprint, read_checkpoint,
    require_full_state, restore_training_state, track_optimizer_steps,
    verify_id_maps, verify_model_state,
)

LOG = logging.getLogger('vits')


def make_config(spec, train, eval_rows):
    sm = SpeakerManager(data_items=train)
    lm = {'bn': 0, 'en': 1}
    chars = ''.join(sorted(set(BASE_CHARS + spec['extra_chars'])))
    missing = set(''.join(r['text'] for r in train + eval_rows)) - set(chars)
    if missing:
        raise ValueError(f'Unapproved characters: {sorted(missing)!r}')
    args = VitsArgs(use_speaker_embedding=True, num_speakers=sm.num_speakers,
                    speaker_embedding_channels=256, use_language_embedding=True,
                    num_languages=2, embedded_language_dim=4, init_discriminator=True)
    config = VitsConfig(
        audio=VitsAudioConfig(sample_rate=RATE, fft_size=1024, win_length=1024, hop_length=256, num_mels=80),
        model_args=args, run_name=spec['run_name'], output_path=spec['output_dir'],
        use_speaker_embedding=True, num_speakers=sm.num_speakers, use_language_embedding=True,
        characters=CharactersConfig(characters_class='TTS.tts.utils.text.characters.Graphemes',
                                    characters=chars.replace(' ', ''), punctuations=' ',
                                    pad='<PAD>', eos='<EOS>', bos='<BOS>', blank='<BLNK>',
                                    phonemes=None, is_unique=True, is_sorted=True),
        datasets=[BaseDatasetConfig(formatter='ljspeech', dataset_name=f'{lang}_hf',
                                    path=spec['data_root'], language=lang) for lang in lm],
        text_cleaner=None, use_phonemes=False, add_blank=True, enable_eos_bos_chars=False,
        batch_size=spec['batch_size'], eval_batch_size=spec['eval_batch_size'], epochs=spec['epochs_per_session'],
        lr_gen=spec['lr_gen'], lr_disc=spec['lr_disc'], mixed_precision=spec['mixed_precision'],
        precision='fp16', training_seed=spec['seed'], cudnn_benchmark=False, cudnn_deterministic=True,
        num_loader_workers=spec['workers'], num_eval_loader_workers=spec['workers'],
        compute_input_seq_cache=False, batch_group_size=0, shuffle=True, drop_last=False,
        min_audio_len=1, max_audio_len=int(6.2*RATE)+100, min_text_len=1,
        run_eval=True, test_delay_epochs=0, save_checkpoints=False,
        save_best_after=0, print_step=spec['print_step'], save_on_interrupt=False,
        distributed_url=spec['distributed_url'],
        test_sentences=[[next(r['text'] for r in eval_rows if r['language']==lang),
                         next(r['speaker_name'] for r in eval_rows if r['language']==lang), None, lang]
                        for lang in lm],
    )
    return config, sm.name_to_id, lm


def check_tokens(model, samples):
    vocab = set(model.tokenizer.characters.vocab)
    for r in samples:
        text = r['text']
        if set(text) - vocab:
            raise ValueError(f"Tokenizer coverage failure in {r['id']}")
        ids = model.tokenizer.text_to_ids(text, language=r['language'])
        if not ids or len(ids) > r['frames'] // 256:
            raise ValueError(f"Alignment length failure in {r['id']}")


def resolve_source_key(name, source):
    """Resolve modern PyTorch names against legacy checkpoints."""

    # Prefer an exact match.
    if name in source:
        return name

    legacy_suffixes = {
        ".parametrizations.weight.original0": ".weight_g",
        ".parametrizations.weight.original1": ".weight_v",
    }

    for modern, legacy in legacy_suffixes.items():
        if name.endswith(modern):
            candidate = name[:-len(modern)] + legacy

            if candidate in source:
                return candidate

    return None


def transfer(model, checkpoint, trusted_pickle=False):
    source = load_weights(
        checkpoint,
        trusted_pickle
    )["model"]

    target = model.state_dict()

    transfer_prefixes = (
        "posterior_encoder.",
        "flow.",
        "waveform_decoder.",
    )

    kept = {}
    skipped = {}
    renamed = {}
    module_report = {}

    for name, tensor in target.items():

        # Only transfer the intended acoustic components.
        if not name.startswith(transfer_prefixes):
            skipped[name] = (
                "new text/speaker/language conditioning "
                "or discriminator"
            )
            continue

        source_key = resolve_source_key(name, source)

        if source_key is None:
            skipped[name] = "missing source tensor"
            continue

        source_tensor = source[source_key]

        # Matching names alone do not guarantee compatibility.
        if source_tensor.shape != tensor.shape:
            skipped[name] = (
                f"shape mismatch: "
                f"{tuple(source_tensor.shape)} -> "
                f"{tuple(tensor.shape)}"
            )
            continue

        kept[name] = source_tensor

        if source_key != name:
            renamed[name] = source_key

    # Report both tensor and element coverage per module.
    for prefix in transfer_prefixes:

        module_keys = [
            name for name in target
            if name.startswith(prefix)
        ]

        if not module_keys:
            raise RuntimeError(
                f"Target module not found: {prefix}"
            )

        loaded_keys = [
            name for name in module_keys
            if name in kept
        ]

        total_elements = sum(
            target[name].numel()
            for name in module_keys
        )

        loaded_elements = sum(
            target[name].numel()
            for name in loaded_keys
        )

        module_name = prefix.rstrip(".")

        module_report[module_name] = {
            "loaded_tensors": len(loaded_keys),
            "total_tensors": len(module_keys),
            "loaded_elements": loaded_elements,
            "total_elements": total_elements,
            "tensor_coverage": (
                len(loaded_keys) / len(module_keys)
            ),
            "element_coverage": (
                loaded_elements / total_elements
            ),
        }

        print(
            f"{module_name:25s} "
            f"tensors={len(loaded_keys)}/{len(module_keys)} "
            f"elements={loaded_elements:,}/{total_elements:,} "
            f"coverage={loaded_elements / total_elements:.2%}"
        )

    # Fail early if an intended acoustic tensor is missing.
    # Do not silently launch an almost randomly initialized model.
    unexpected = {
        name: reason
        for name, reason in skipped.items()
        if name.startswith(transfer_prefixes)
    }

    if unexpected:
        details = "\n".join(
            f"{name}: {reason}"
            for name, reason in unexpected.items()
        )

        raise RuntimeError(
            "Incomplete acoustic weight transfer:\n"
            + details
        )

    # Retain the fresh initialization of intentionally reset modules.
    # Strict loading then verifies the complete target state.
    target.update(kept)
    model.load_state_dict(target, strict=True)

    return {
        "loaded_tensors": sorted(kept),
        "skipped": skipped,
        "renamed_tensors": renamed,
        "module_report": module_report,
        "loaded_elements": sum(
            tensor.numel()
            for tensor in kept.values()
        ),
        "total_elements": sum(
            tensor.numel()
            for tensor in target.values()
        ),
    }


def reuse_audio_lengths(samples):
    """Reuse validated frame counts instead of rescanning WAV files."""
    import TTS.tts.datasets.dataset as dataset_module

    lengths = {
        row["audio_file"]: int(row["frames"])
        for row in samples
    }

    original_get_audio_size = dataset_module.get_audio_size

    def cached_get_audio_size(audio_path):
        key = os.fspath(audio_path)

        if key in lengths:
            return lengths[key]

        return original_get_audio_size(audio_path)

    dataset_module.get_audio_size = cached_get_audio_size

    LOG.info("Cached %d audio lengths", len(lengths))

class TrainingVits(Vits):
    def on_init_start(self, trainer):
        # Coqui writes shared ID files in this hook. Only the main rank owns them.
        if trainer.args.rank == 0:
            super().on_init_start(trainer)


class SessionTrainer(Trainer):
    @staticmethod
    def init_training(args, coqpit_overrides, config=None):
        # continue_path points at the new session directory. The validated config
        # and selected checkpoint are applied by this worker.
        return config, {}

    def _fit(self):
        try:
            super()._fit()
        except StopAtBoundary:
            pass

    def _restore_best_loss(self):
        # Resume already restored the historical best metric during initialization.
        return

    def _setup_logger_config(self, log_file):
        super()._setup_logger_config(log_file)
        if self.args.rank > 0:
            logging.getLogger('trainer').propagate = False

    def _grad_clipping(self, grad_clip, optimizer, scaler):
        if self.num_gpus > 1:
            average_gradients(optimizer, self.num_gpus)
        return super()._grad_clipping(grad_clip, optimizer, scaler)

    def optimize(self, batch, optimizer, scaler, criterion, scheduler, **kwargs):
        # The pinned Trainer calls train_step on the unwrapped VITS module. Its
        # DDP reducer never sees those forwards, so reduce each GAN optimizer
        # before clipping or AMP unscale. FP32 uses a separate clipping path.
        if self.num_gpus < 2 or self.use_amp_scaler:
            return super().optimize(batch, optimizer, scaler, criterion, scheduler, **kwargs)
        before_clip = self.callbacks.before_gradient_clipping

        def synchronize(trainer):
            average_gradients(optimizer, self.num_gpus)
            before_clip(trainer)

        self.callbacks.before_gradient_clipping = synchronize
        try:
            return super().optimize(batch, optimizer, scaler, criterion, scheduler, **kwargs)
        finally:
            self.callbacks.before_gradient_clipping = before_clip


def resumed_config(config, spec, state, checkpoint, train_config):
    source = state['config']
    saved_config = read_json(Path(spec['resume_dir']) / 'config.json')
    model_paths = {'language_ids_file', 'speakers_file'}
    for key in ('audio', 'characters', 'model_args', 'model', 'use_phonemes', 'add_blank',
                'run_name', 'text_cleaner', 'optimizer', 'lr_scheduler_gen', 'lr_scheduler_disc',
                'scheduler_after_epoch', 'mixed_precision', 'precision'):
        if key == 'model_args':
            left = {name: value for name, value in source[key].items() if name not in model_paths}
            right = {name: value for name, value in saved_config[key].items() if name not in model_paths}
        else:
            left, right = source.get(key), saved_config.get(key)
        if left != right:
            raise ValueError(f'Checkpoint and saved config differ in {key}')
    if source['audio'] != train_config.audio.to_dict() or source['use_phonemes']:
        raise ValueError('Checkpoint audio or tokenizer configuration is incompatible with current data')

    config.load_json(str(Path(spec['resume_dir']) / 'config.json'))
    config.output_path = spec['output_dir']
    config.distributed_url = spec['distributed_url']
    config.datasets = train_config.datasets
    config.num_loader_workers = config.num_eval_loader_workers = spec['workers']
    config.batch_size = spec['batch_size']
    config.eval_batch_size = spec['eval_batch_size']
    config.epochs = checkpoint_progress(state, checkpoint)[1] + spec['epochs_per_session']
    config.save_checkpoints = config.save_on_interrupt = False
    config.print_step = spec['print_step']
    config.speakers_file = config.language_ids_file = None
    config.model_args.speakers_file = config.model_args.language_ids_file = None
    # Restore the saved weights after the model's init hook. Disable optional
    # reinitialization flags as well to keep resume independent of init settings.
    config.model_args.reinit_DP = config.model_args.reinit_text_encoder = False
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world-size', type=int, default=1)
    parser.add_argument('--group-id', default='')
    parser.add_argument('--session-dir', required=True)
    opts = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    spec_path = runtime_output_path(Path(opts.spec).resolve(strict=True))
    spec_dir = spec_path.parent
    spec = read_json(spec_path)
    runtime_output_path(spec['output_dir'])
    runtime_output_path(opts.session_dir)
    manifest = read_json(Path(spec['data_root']) / 'manifest.json')
    if manifest['provenance'] != spec['provenance'] or manifest_fingerprint(manifest) != spec['manifest_fingerprint']:
        raise ValueError('Prepared data changed since this session was configured')
    if not torch.cuda.is_available() or torch.cuda.device_count() != opts.world_size:
        raise RuntimeError('CUDA visibility does not match the requested GPU count')
    mode = spec['init_mode']
    if mode not in {'transfer', 'scratch', 'resume'} or (mode == 'resume') != bool(opts.checkpoint):
        raise ValueError('Resume requires exactly one selected training checkpoint')
    torch.manual_seed(spec['seed'])
    random.seed(spec['seed'])
    np.random.seed(spec['seed'])
    train, val = select_samples(manifest, spec['data_root'], spec['limit_train'], spec['limit_eval'], spec['seed'])
    reuse_audio_lengths(train + val)
    if len(train) < spec['batch_size'] * opts.world_size or len(val) < spec['eval_batch_size'] * opts.world_size:
        raise ValueError('Too few examples for the configured batches and GPU count')
    config, speakers, languages = make_config(spec, train, val)
    checkpoint = None
    if mode == 'resume':
        verify_id_maps(spec['resume_dir'], speakers, languages)
        checkpoint = read_checkpoint(opts.checkpoint)
        require_full_state(checkpoint, use_amp=spec['mixed_precision'])
        config = resumed_config(VitsConfig(), spec, checkpoint, opts.checkpoint, config)
    model = make_model(config, speakers, languages, model_class=TrainingVits)
    if checkpoint is not None:
        if model.tokenizer.characters.vocab != read_json(Path(spec['resume_dir']) / 'vocabulary.json'):
            raise ValueError('Tokenizer vocabulary or token IDs differ from the saved experiment')
        verify_model_state(model, checkpoint['model'])
    check_tokens(model, train + val)
    report = transfer(model, spec['base_checkpoint'], spec['trust_base_pickle']) if mode == 'transfer' else None
    if opts.rank == 0:
        LOG.info('Initialization mode: %s', mode)
    session = TrainingSession(spec, spec_dir / 'stop_requested', opts.world_size, save_checkpoint)

    def initialize(trainer):
        nonlocal checkpoint
        track_optimizer_steps(trainer)
        if checkpoint is not None:
            trainer.model.load_state_dict(checkpoint['model'], strict=True)
            if trainer.args.rank == 0:
                LOG.info('Selected checkpoint: %s', opts.checkpoint)
                if 'training_state_version' not in checkpoint:
                    LOG.warning('Legacy checkpoint counters inferred from Trainer 0.3.1 save timing')
            restore_training_state(trainer, checkpoint, opts.checkpoint, spec['epochs_per_session'])
            session.carry_best(trainer, spec['resume_dir'], trainer.total_steps_done, checkpoint, opts.checkpoint)
            checkpoint = None

    args = TrainerArgs(continue_path=opts.session_dir, use_ddp=opts.world_size > 1,
                       rank=opts.rank, group_id=opts.group_id)
    trainer = SessionTrainer(
        args, model.config, spec['output_dir'], model=model, train_samples=train, eval_samples=val,
        parse_command_line_args=False, callbacks={
            'on_init_end': initialize,
            'on_train_epoch_start': session.prepare_loader,
            'on_epoch_end': session.finish_epoch,
        },
    )
    if opts.rank == 0:
        run = Path(trainer.output_path)
        write_json(run / 'run_spec.json', spec)
        write_json(run / 'speaker_map.json', speakers)
        write_json(run / 'language_map.json', languages)
        write_json(run / 'vocabulary.json', model.tokenizer.characters.vocab)
        if report is not None:
            write_json(run / 'transfer_report.json', report)
        elif mode == 'resume':
            previous_report = Path(spec['resume_dir']) / 'transfer_report.json'
            if previous_report.is_file():
                shutil.copyfile(previous_report, run / 'transfer_report.json')
        shutil.copyfile(Path(spec['data_root']) / 'data_report.json', run / 'data_report.json')
        write_json(spec_dir / 'active_run.json', {'path': str(run)})
    with wandb_metrics(trainer, spec, opts.world_size, resuming=mode == 'resume'):
        trainer.fit()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    write_json(spec_dir / f'finished_rank_{opts.rank}.json', {
        'rank': opts.rank, 'run': str(trainer.output_path), 'completed_epochs': session.completed,
        'global_step': trainer.total_steps_done,
    })


if __name__ == '__main__':
    main()
