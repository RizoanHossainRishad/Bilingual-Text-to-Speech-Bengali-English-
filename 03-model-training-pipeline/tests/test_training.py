"""CPU checks for checkpoint selection, state restoration, and virtual epochs."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from source.core.training_session import (
    STATE_VERSION, StopAtBoundary, TrainingSession, VirtualBatchSampler, atomic_write,
    average_gradients, checkpoint_due, checkpoint_progress, dataset_provenance, manifest_fingerprint, read_checkpoint,
    require_full_state, restore_training_state, save_training_checkpoint,
    select_checkpoint, track_optimizer_steps, verify_id_maps, verify_model_state,
)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name)

    def trainer(self, epochs, step=0):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        optimizers = [torch.optim.AdamW(layer.parameters(), lr=0.01) for layer in model]
        return SimpleNamespace(
            model=model, optimizer=optimizers, scheduler=[torch.optim.lr_scheduler.ExponentialLR(o, 0.9)
                                                          for o in optimizers],
            scaler=torch.amp.GradScaler('cpu', growth_interval=1), use_amp_scaler=True,
            total_steps_done=step, epochs_done=0, config=SimpleNamespace(epochs=epochs),
            args=SimpleNamespace(rank=0), output_path=self.run_dir,
            best_loss={'train_loss': 2.0, 'eval_loss': 1.5}, _stepped_optimizers=set(),
        )

    def state(self, trainer, completed):
        return dict(model=trainer.model.state_dict(), config={'save_step': 1000},
                    optimizer=[o.state_dict() for o in trainer.optimizer],
                    scheduler=[s.state_dict() for s in trainer.scheduler],
                    scaler=trainer.scaler.state_dict(), best_loss=trainer.best_loss,
                    step=trainer.total_steps_done, epoch=completed, training_state_version=STATE_VERSION)

    def write(self, name, state):
        path = self.run_dir / name
        torch.save(state, path)
        return path

    def training_epoch(self, trainer, batches=10):
        for _ in range(batches):
            for layer, optimizer in zip(trainer.model, trainer.optimizer, strict=True):
                optimizer.zero_grad(set_to_none=True)
                loss = layer(torch.ones(1, 2)).square().mean()
                trainer.scaler.scale(loss).backward()
                trainer.scaler.step(optimizer)
            trainer.scaler.update()
            trainer.total_steps_done += 1
        for scheduler in trainer.scheduler:
            scheduler.step()

    def test_numerical_order_corruption_and_incomplete_fallback(self):
        trainer = self.trainer(2)
        for step in (9, 100, 150):
            trainer.total_steps_done = step
            self.write(f'checkpoint_{step}.pth', self.state(trainer, 1))
        (self.run_dir / 'checkpoint_150.pth').write_bytes(b'PK truncated')
        self.write('checkpoint_101.pth', dict(self.state(trainer, 1), optimizer=None))
        self.write('best_model_200.pth', self.state(trainer, 1))
        with self.assertLogs('vits.session', 'WARNING') as logs:
            chosen = select_checkpoint(self.run_dir, use_amp=True)
        self.assertEqual(chosen.name, 'checkpoint_100.pth')
        self.assertIn('discriminator optimizer', '\n'.join(logs.output))

    def test_explicit_path_and_failure(self):
        state = self.state(self.trainer(2), 1)
        first = self.write('checkpoint_10.pth', state)
        self.write('checkpoint_100.pth', state)
        self.assertEqual(select_checkpoint(self.run_dir, first.name, use_amp=True), first)
        broken = self.write('bad.pth', dict(state, scheduler=None))
        with self.assertRaisesRegex(ValueError, 'generator scheduler'):
            select_checkpoint(self.run_dir, broken, use_amp=True)

    def test_automatic_resume_considers_only_regular_checkpoints(self):
        state = self.state(self.trainer(2), 1)
        self.write('best_model_9.pth', state)
        self.write('best_model_12.pth', dict(state, scaler=None))
        with self.assertRaisesRegex(ValueError, 'No valid full-state checkpoint'):
            select_checkpoint(self.run_dir, use_amp=True)

    def test_model_shape_and_identity_map_rejections(self):
        trainer = self.trainer(2)
        state = trainer.model.state_dict()
        state['0.weight'] = torch.zeros(4, 4)
        with self.assertRaisesRegex(ValueError, 'tensor shape'):
            verify_model_state(trainer.model, state)
        (self.run_dir / 'speaker_map.json').write_text(json.dumps({'bn': 0}))
        (self.run_dir / 'language_map.json').write_text(json.dumps({'bn': 0, 'en': 1}))
        with self.assertRaisesRegex(ValueError, 'Speaker mapping'):
            verify_id_maps(self.run_dir, {'bn': 1}, {'bn': 0, 'en': 1})
        with self.assertRaisesRegex(ValueError, 'Language mapping'):
            verify_id_maps(self.run_dir, {'bn': 0}, {'bn': 1, 'en': 0})

    def test_dataset_identity_survives_path_changes_and_checks_sample_order(self):
        original = {'bn': {'local_files': {'/old/train-000.parquet': 'sha'}},
                    'en': {'repo': 'example/en', 'revision': 'commit'}}
        moved = {'bn': {'local_files': {'/new/train-000.parquet': 'sha'}}, 'en': original['en']}
        self.assertEqual(dataset_provenance(original), dataset_provenance(moved))
        moved['bn']['local_files']['/new/train-000.parquet'] = 'new-sha'
        self.assertNotEqual(dataset_provenance(original), dataset_provenance(moved))
        row = dict(id='bn/train/0', sha256='hash', text='sample', speaker_name='bn_speaker',
                   language='bn', split='train', frames=123)
        rows = [row, dict(row, id='bn/train/1')]
        self.assertNotEqual(manifest_fingerprint({'samples': rows}),
                            manifest_fingerprint({'samples': rows[::-1]}))

    def test_legacy_counters_and_missing_scheduler(self):
        legacy = {'step': 2000, 'epoch': 4, 'config': {'save_step': 1000}}
        self.assertEqual(checkpoint_progress(legacy, 'checkpoint_2000.pth'), (2001, 4))
        self.assertEqual(checkpoint_progress(legacy, 'best_model_2000.pth'), (2000, 5))
        legacy['step'] = 2001
        self.assertEqual(checkpoint_progress(legacy, 'checkpoint_2001.pth'), (2001, 4))
        legacy = self.state(self.trainer(2), 1)
        legacy.pop('training_state_version')
        legacy['scheduler'][1] = None
        with self.assertRaisesRegex(ValueError, 'generator scheduler'):
            require_full_state(legacy, use_amp=True)
        legacy.pop('optimizer')
        with self.assertRaisesRegex(ValueError, 'generator optimizer'):
            require_full_state(legacy, use_amp=True)

    def test_two_epoch_resume_with_optimizer_scheduler_and_amp(self):
        first = self.trainer(2)
        for _ in range(2):
            self.training_epoch(first)
        path = self.write('checkpoint_20.pth', self.state(first, 2))
        state = read_checkpoint(path)
        resumed = self.trainer(4)
        verify_model_state(resumed.model, state['model'])
        resumed.model.load_state_dict(state['model'], strict=True)
        restore_training_state(resumed, state, path, additional_epochs=2)
        self.assertEqual((resumed.epochs_done, resumed.total_steps_done), (2, 20))
        self.assertEqual(resumed.scaler.state_dict(), first.scaler.state_dict())
        for current, expected in zip(resumed.scheduler, first.scheduler, strict=True):
            self.assertEqual(current.state_dict(), expected.state_dict())
        for current, expected in zip(resumed.optimizer, first.optimizer, strict=True):
            self.assertEqual(current.state_dict()['param_groups'], expected.state_dict()['param_groups'])
            for key, buffers in expected.state_dict()['state'].items():
                for name, tensor in buffers.items():
                    torch.testing.assert_close(current.state_dict()['state'][key][name], tensor)
        for epoch in range(resumed.epochs_done, resumed.config.epochs):
            self.training_epoch(resumed)
            resumed.epochs_done = epoch + 1
        self.assertEqual((resumed.epochs_done, resumed.total_steps_done), (4, 40))

    def test_incompatible_optimizer_lr_or_parameters(self):
        first = self.trainer(2)
        self.training_epoch(first)
        state = self.state(first, 1)
        state['scheduler'][1]['_last_lr'] = [0.5]
        with self.assertRaisesRegex(ValueError, 'generator.*learning rates'):
            restore_training_state(self.trainer(3), state, 'checkpoint_10.pth', 2)
        state = self.state(first, 1)
        state['optimizer'][0]['param_groups'][0]['params'].pop()
        with self.assertRaisesRegex(ValueError, 'discriminator'):
            restore_training_state(self.trainer(3), state, 'checkpoint_10.pth', 2)

    def test_epoch_frequency_final_and_graceful_stop(self):
        self.assertEqual([i for i in range(1, 6) if checkpoint_due(i, 5, 2)], [2, 4, 5])
        trainer = self.trainer(5, step=10)
        trainer.train_loader = list(range(10))
        trainer.epochs_done = 0
        spec = {'save_every_n_epochs': 2, 'keep_last_n_checkpoints': 3}
        stop = self.run_dir / 'stop_requested'
        stop.touch()
        calls = []
        session = TrainingSession(spec, stop, 1, lambda *args, **kwargs: calls.append(kwargs))
        session.start_step = 0
        with self.assertRaises(StopAtBoundary):
            session.finish_epoch(trainer)
        self.assertEqual((calls[0]['epoch'], calls[0]['current_step']), (1, 10))

    def test_atomic_write_and_native_retention_contract(self):
        old = self.run_dir / 'checkpoint_1.pth'
        old.write_bytes(b'first')
        new = self.run_dir / 'checkpoint_2.pth'
        def fail(path):
            path.write_bytes(b'incomplete')
            raise OSError('disk full')
        with self.assertRaises(OSError):
            atomic_write(new, fail)
        self.assertFalse(new.exists())
        self.assertEqual(list(self.run_dir.iterdir()), [old])

        def native_save(config, model, output, *, current_step, save_func, save_n_checkpoints, **state):
            self.assertTrue(old.exists())
            destination = Path(output) / f'checkpoint_{current_step}.pth'
            state['optimizer'] = [optimizer.state_dict() for optimizer in state['optimizer']]
            state['scheduler'] = [scheduler.state_dict() for scheduler in state['scheduler']]
            state['scaler'] = state['scaler'].state_dict()
            state['model'] = model.state_dict()
            state['step'] = current_step
            state['config'] = {}
            save_func(state, destination)
            self.assertTrue(destination.is_file())
            self.assertEqual(save_n_checkpoints, 1)
            old.unlink()

        trainer = self.trainer(2, step=2)
        save_training_checkpoint(trainer, 2, 1, native_save)
        self.assertFalse(old.exists())
        self.assertEqual(read_checkpoint(new)['training_state_version'], STATE_VERSION)
        self.assertEqual(select_checkpoint(self.run_dir, use_amp=True), new)

    def test_amp_successful_steps_feed_epoch_scheduler(self):
        trainer = self.trainer(2)
        track_optimizer_steps(trainer)
        self.training_epoch(trainer, 1)
        self.assertEqual(trainer._stepped_optimizers, {0, 1})


class SamplingTests(unittest.TestCase):
    def test_rank_lengths_coverage_and_continuation(self):
        rank0 = VirtualBatchSampler(37, 3, 3, 9, 0, 2)
        rank1 = VirtualBatchSampler(37, 3, 3, 9, 1, 2)
        long0 = VirtualBatchSampler(37, 3, 12, 9, 0, 2)
        long1 = VirtualBatchSampler(37, 3, 12, 9, 1, 2)
        together = []
        for start in (0, 3, 6, 9):
            rank0.start_step = rank1.start_step = start
            self.assertEqual(len(rank0), 3)
            for left, right in zip(rank0, rank1, strict=True):
                self.assertFalse(set(left) & set(right))
                together.append(left + right)
        self.assertEqual(set(sum(together[:7], [])), set(range(37)))
        self.assertEqual(together, [a + b for a, b in zip(long0, long1, strict=True)])
        self.assertNotEqual(together[0], together[7])

    def test_steps_per_epoch_can_exceed_one_pass(self):
        for steps in (100, 500, 1000, 2000):
            sampler = VirtualBatchSampler(31, 4, steps, 123, 1, 2)
            self.assertEqual(len(sampler), steps)
            self.assertEqual(sum(1 for _ in sampler), steps)

    def test_optimizer_gradients_are_rank_averaged(self):
        model = torch.nn.Linear(2, 1, bias=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        model.weight.grad = torch.tensor([[2.0, 4.0]])
        with patch('torch.distributed.all_reduce', side_effect=lambda flat: flat.add_(
            torch.tensor([1.0, 6.0, 8.0])
        )):
            average_gradients(optimizer, 2)
        torch.testing.assert_close(model.weight.grad, torch.tensor([[4.0, 6.0]]))


if __name__ == '__main__':
    unittest.main()
