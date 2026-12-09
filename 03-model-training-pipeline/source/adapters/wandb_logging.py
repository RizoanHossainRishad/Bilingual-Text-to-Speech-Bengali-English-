"""Mirror Coqui scalar metrics to W&B while keeping its local dashboard."""
import logging
from contextlib import contextmanager
from numbers import Real

from torch import Tensor

LOG = logging.getLogger('vits.wandb')


class WandbMetricsLogger:
    def __init__(self, dashboard, run):
        self.dashboard = dashboard
        self.run = run
        self.active = True

    def __getattr__(self, name):
        return getattr(self.dashboard, name)

    def train_step_stats(self, step, stats):
        self.dashboard.train_step_stats(step, stats)
        self.log_scalars('train', step, stats)

    def train_epoch_stats(self, step, stats):
        self.dashboard.train_epoch_stats(step, stats)
        self.log_scalars('train_epoch', step, stats)

    def eval_stats(self, step, stats):
        self.dashboard.eval_stats(step, stats)
        self.log_scalars('validation', step, stats)

    def log_scalars(self, namespace, step, stats):
        if not self.active:
            return
        try:
            metrics = {'global_step': step}
            for name, value in stats.items():
                if isinstance(value, Tensor) and value.numel() == 1:
                    value = value.detach().item()
                if isinstance(value, Real):
                    metrics[f'{namespace}/{name}'] = float(value)
            if len(metrics) > 1:
                self.run.log(metrics)
        except Exception as exc:
            self.active = False
            LOG.warning('W&B metric logging stopped (%s). Check the local TensorBoard logs.',
                        type(exc).__name__)


@contextmanager
def wandb_metrics(trainer, spec, world_size, resuming=False):
    tracking = spec.get('wandb', {})
    if trainer.args.rank != 0 or tracking.get('mode', 'disabled') == 'disabled':
        yield
        return

    run = None
    dashboard = trainer.dashboard_logger
    exit_code = 1
    try:
        try:
            import wandb

            config = {
                key: spec[key] for key in (
                    'init_mode', 'seed', 'epochs_per_session', 'steps_per_epoch', 'batch_size', 'eval_batch_size',
                    'lr_gen', 'lr_disc', 'mixed_precision',
                )
            }
            config['world_size'] = world_size
            run = wandb.init(
                mode=tracking['mode'], project=tracking['project'], entity=tracking.get('entity'),
                name=spec['run_name'], group=spec['run_name'], job_type='resume' if resuming else 'train',
                dir=str(trainer.output_path), config=config, sync_tensorboard=False,
                settings=wandb.Settings(
                    console='off', disable_code=True, disable_git=True, disable_job_creation=True,
                    x_disable_meta=True, x_disable_stats=True, x_save_requirements=False,
                    login_timeout=15, init_timeout=30, finish_timeout=30, use_dot_wandb=False,
                ),
            )
            run.define_metric('global_step')
            for namespace in ('train', 'train_epoch', 'validation'):
                run.define_metric(f'{namespace}/*', step_metric='global_step')
            trainer.dashboard_logger = WandbMetricsLogger(dashboard, run)
        except Exception as exc:
            LOG.warning('W&B setup failed (%s). Continuing with local TensorBoard logs.',
                        type(exc).__name__)

        yield
        exit_code = 0
    finally:
        trainer.dashboard_logger = dashboard
        if run is not None:
            try:
                run.finish(exit_code=exit_code)
            except Exception as exc:
                LOG.warning('Could not finish the W&B run (%s). Local run files are in %s.',
                            type(exc).__name__, trainer.output_path)
