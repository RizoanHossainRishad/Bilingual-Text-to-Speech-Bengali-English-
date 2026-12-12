"""Launch one Coqui worker per GPU and propagate worker failures."""
import argparse
import fcntl
import os
import socket
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from data_pipeline.pipeline import read_json, write_json
from source.config.settings import STAGE, gpu_indices, load_env, runtime_output_path
from source.core.training_session import select_checkpoint


def launch(spec_path, gpus=None):
    spec_path = runtime_output_path(Path(spec_path).resolve(strict=True))
    spec = read_json(spec_path)
    lock_root = Path(spec['resume_dir']) if spec['init_mode'] == 'resume' else spec_path.parent
    with (lock_root / '.launch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('This session spec or resume directory is already in use') from exc
        return launch_workers(spec_path, gpus)


def launch_workers(spec_path, gpus):
    spec = read_json(spec_path)
    output_dir = runtime_output_path(spec['output_dir'])
    requested = gpus or spec['gpu_ids']
    if (requested == 'cpu') != (spec['gpu_ids'] == 'cpu'):
        raise ValueError('Set YOURTTS_GPU_IDS before creating the spec to change CPU/GPU mode')
    devices = ['cpu'] if requested == 'cpu' else gpu_indices(requested)
    world_size = len(devices)
    if spec.get('expected_world_size') not in (None, world_size):
        raise ValueError('Resume with the saved GPU count to preserve global batch size and sampling position')
    checkpoint = None
    if spec['init_mode'] == 'resume':
        checkpoint = select_checkpoint(spec['resume_dir'], spec['checkpoint_path'], use_amp=spec['mixed_precision'])
        # Coqui publishes a new config at initialization. All workers need the
        # same prior configuration, even when continuing in the same directory.
        cfg_snapshot = spec_path.with_name('resume_config.json')
        write_json(cfg_snapshot, read_json(Path(spec['resume_dir']) / 'config.json'))
        spec['resume_config'] = str(cfg_snapshot)

    load_env()
    mode = spec.get('wandb', {}).get('mode', 'disabled')
    wandb_api_key = os.environ.get('WANDB_API_KEY') if mode == 'online' else None
    # Allocate a fresh address for each launch, including reruns of the same spec.
    if world_size == 1:
        spec['distributed_url'] = 'env://'
    else:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            spec['distributed_url'] = f'tcp://127.0.0.1:{sock.getsockname()[1]}'
    spec['world_size'] = world_size
    write_json(spec_path, spec)
    group = uuid.uuid4().hex[:12]
    run_name = spec['run_name']
    if run_name in {'', '.', '..'} or Path(run_name).name != run_name:
        raise ValueError('Invalid experiment name in the run spec')
    session_dir = output_dir / f'{run_name}-{group}'
    if checkpoint is not None and not spec['checkpoint_path']:
        session_dir = Path(spec['resume_dir'])
    else:
        session_dir.mkdir(parents=True, exist_ok=False)
    run_lock = None
    if str(session_dir) != spec.get('resume_dir'):
        run_lock = (session_dir / '.launch.lock').open('a')
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop_file = spec_path.with_name('stop_requested')
    stop_file.unlink(missing_ok=True)
    spec_path.with_name('active_run.json').unlink(missing_ok=True)
    for rank in range(world_size):
        spec_path.with_name(f'finished_rank_{rank}.json').unlink(missing_ok=True)

    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    env['MPLBACKEND'] = 'Agg'
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['CUDA_VISIBLE_DEVICES'] = '' if devices == ['cpu'] else ','.join(devices)
    env.setdefault('OMP_NUM_THREADS', '1')
    env.pop('HF_TOKEN', None)
    env.pop('WANDB_API_KEY', None)
    procs = []
    try:
        for rank in range(world_size):
            args = [sys.executable, '-m', 'source.core.train_yourtts', '--spec', str(spec_path),
                    '--rank', str(rank), '--world-size', str(world_size),
                    '--group-id', group, '--session-dir', str(session_dir)]
            if checkpoint is not None:
                args.extend(['--checkpoint', str(checkpoint)])
            worker_env = {**env, 'RANK': str(rank)}
            if rank == 0 and wandb_api_key:
                worker_env['WANDB_API_KEY'] = wandb_api_key
            procs.append(subprocess.Popen(args, cwd=STAGE, env=worker_env, start_new_session=True))
        while True:
            try:
                statuses = [worker.poll() for worker in procs]
                failures = [f'rank {rank} (exit {status})' for rank, status in enumerate(statuses)
                            if status not in (None, 0)]
                if failures:
                    raise RuntimeError(f'Training worker failed for {", ".join(failures)}. '
                                       f'See the worker output above. Run directory: {session_dir}')
                if None not in statuses:
                    break
                time.sleep(1)
            except KeyboardInterrupt:
                if stop_file.exists():
                    raise
                stop_file.touch()
                print('Stop requested. Waiting for the workers to finish and save the current epoch.', flush=True)
        markers = [read_json(spec_path.with_name(f'finished_rank_{i}.json')) for i in range(world_size)]
        progress = {(marker['completed_epochs'], marker['global_step'], marker['run']) for marker in markers}
        if len(progress) != 1:
            raise RuntimeError(f'Training workers disagree on final progress: {markers}')
        completed, steps, _ = progress.pop()
        status = 'Stopped at an epoch boundary' if stop_file.is_file() else 'Training complete'
        print(f'{status}. Completed epochs: {completed}. Global step: {steps}. Run directory: {session_dir}')
        return session_dir
    finally:
        for worker in procs:
            if worker.poll() is None:
                try:
                    os.killpg(worker.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for worker in procs:
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                worker.wait()
        if run_lock is not None:
            run_lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--gpus', help='Override GPU indices in the run spec')
    args = parser.parse_args()
    launch(args.spec, gpus=args.gpus)
