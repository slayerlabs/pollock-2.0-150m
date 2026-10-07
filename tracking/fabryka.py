"""Small, dependency-free client for the Fabryka Track event API."""

import atexit
import json
import math
import os
import platform
import queue
import socket
import subprocess
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .base import Tracker


def _command(*args):
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _metadata():
    gpu_models = (
        _command('nvidia-smi', '--query-gpu=name', '--format=csv,noheader') or ''
    ).splitlines()
    cuda_driver = _command(
        'nvidia-smi',
        '--query-gpu=driver_version',
        '--format=csv,noheader,nounits',
    )
    try:
        import torch
        torch_version = torch.__version__
        torch_cuda = torch.version.cuda
    except ImportError:
        torch_version = None
        torch_cuda = None
    return {
        'hostname': socket.gethostname(),
        'gpu_models': gpu_models,
        'gpu_count': len(gpu_models),
        'cuda_driver': cuda_driver,
        'cuda': torch_cuda,
        'pytorch': torch_version,
        'python': platform.python_version(),
        'pid': os.getpid(),
    }


class FabrykaTracker(Tracker):
    """Persist Fabryka events locally before uploading them in the background."""

    backend = 'fabryka'

    def __init__(self, api_url=None, api_key=None, spool_dir=None):
        self.api_url = (
            api_url or os.environ.get('FABRYKA_API_URL') or 'https://track.fabryka.ai'
        ).rstrip('/')
        self.api_key = (
            os.environ.get('FABRYKA_API_KEY') if api_key is None else api_key
        )
        self.spool_dir = Path(
            spool_dir or Path('~/.fabryka-track/spool').expanduser()
        )
        self.run_id = None
        self.last_error = None
        self._queue = queue.Queue()
        self._stop = threading.Event()
        self._worker = None
        self._system_worker = None
        self._last_step = -1
        self._lock = threading.Lock()

    @property
    def connected(self):
        return bool(self.api_key)

    def start(
        self,
        project,
        name,
        config=None,
        experiment=None,
        note='',
        resume_state=None,
        initial_step=0,
    ):
        if self.run_id:
            raise RuntimeError('A run is already active')
        try:
            self.spool_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.last_error = type(exc).__name__
            return self
        resume_state = resume_state or {}
        resumed_run_id = resume_state.get('run_id')
        self.run_id = resumed_run_id or str(uuid.uuid4())
        self._last_step = initial_step
        self._stop.clear()
        self._restore_spool()
        metadata = _metadata()
        if experiment:
            metadata['experiment'] = experiment
        if resumed_run_id:
            self._emit('run.finish', {'run_id': self.run_id, 'state': 'running'})
        self._emit(
            'run.init',
            {
                'run_id': self.run_id,
                'project': project,
                'name': name,
                'config': config or {},
                'metadata': metadata,
                'note': note,
            },
        )
        if self.connected:
            self._start_workers()
        atexit.register(self._atexit)
        return self

    def log_metrics(self, metrics, step=None):
        if not self.run_id:
            return
        with self._lock:
            if step is None:
                step = self._last_step + 1
            self._last_step = max(self._last_step, step)
        values = {
            str(key): float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        }
        if values:
            self._emit(
                'run.metrics',
                {'run_id': self.run_id, 'step': step, 'metrics': values},
            )

    def log_message(self, message, level='info'):
        if self.run_id:
            self._emit(
                'run.log',
                {
                    'run_id': self.run_id,
                    'message': str(message),
                    'level': level,
                },
            )

    def finish(self, state='finished', timeout=5):
        if not self.run_id:
            return
        self._emit('run.finish', {'run_id': self.run_id, 'state': state})
        deadline = time.monotonic() + timeout
        while self.connected and self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.05)
        self._stop.set()
        if self._worker:
            self._worker.join(timeout=1)
        if self._system_worker:
            self._system_worker.join(timeout=1)
        self.run_id = None

    def checkpoint(self, step, tokens):
        self.log_metrics(
            {'checkpoint/step': step, 'checkpoint/tokens': tokens},
            step=step,
        )
        self.log_message(f'checkpoint saved at step {step}')

    def state_dict(self):
        if not self.run_id:
            return None
        return {
            'version': 1,
            'backend': self.backend,
            'data': {'run_id': self.run_id},
        }

    def status_message(self):
        if self.run_id is None:
            return f'Fabryka Track disabled: could not write spool ({self.last_error})'
        if self.connected:
            return f'Fabryka Track run: {self.api_url}/run/{self.run_id}'
        return (
            'FABRYKA_API_KEY is unset; tracking events will remain in '
            f'{self.spool_dir}'
        )

    def _emit(self, event_type, payload):
        event_id = str(uuid.uuid4())
        event = {
            'id': event_id,
            'type': event_type,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'payload': payload,
        }
        path = self.spool_dir / f'{time.time_ns()}-{event_id}.jsonl'
        temporary = path.with_suffix('.tmp')
        try:
            temporary.write_text(
                json.dumps(event, separators=(',', ':'), allow_nan=False) + '\n',
                encoding='utf-8',
            )
            os.replace(temporary, path)
            self._queue.put(path)
        except (OSError, TypeError, ValueError) as exc:
            self.last_error = type(exc).__name__
            temporary.unlink(missing_ok=True)

    def _restore_spool(self):
        for path in sorted(self.spool_dir.glob('*.jsonl')):
            self._queue.put(path)

    def _start_workers(self):
        self._worker = threading.Thread(
            target=self._upload_loop,
            name='fabryka-uploader',
            daemon=True,
        )
        self._worker.start()
        self._system_worker = threading.Thread(
            target=self._system_loop,
            name='fabryka-system',
            daemon=True,
        )
        self._system_worker.start()

    def _upload_loop(self):
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
        }
        while not self._stop.is_set() or not self._queue.empty():
            try:
                path = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                event = json.loads(path.read_text(encoding='utf-8'))
                request = urllib.request.Request(
                    f'{self.api_url}/api/events',
                    data=json.dumps({'events': [event]}, allow_nan=False).encode(),
                    headers=headers,
                    method='POST',
                )
                with urllib.request.urlopen(request, timeout=3) as response:
                    if not 200 <= response.status < 300:
                        raise OSError(f'Fabryka returned HTTP {response.status}')
                path.unlink(missing_ok=True)
                self.last_error = None
            except Exception as exc:
                self.last_error = type(exc).__name__
                if not self._stop.wait(1):
                    self._queue.put(path)
            finally:
                self._queue.task_done()

    def _system_loop(self):
        while not self._stop.wait(30):
            if not self.run_id:
                return
            metrics = {'system/heartbeat': 1.0}
            output = _command(
                'nvidia-smi',
                '--query-gpu=utilization.gpu,memory.used,power.draw',
                '--format=csv,noheader,nounits',
            )
            if output:
                try:
                    rows = [
                        [float(value.strip()) for value in row.split(',')]
                        for row in output.splitlines()
                    ]
                    metrics.update(
                        {
                            'system/gpu_utilization': sum(row[0] for row in rows) / len(rows),
                            'system/vram_mb': sum(row[1] for row in rows),
                            'system/power_w': sum(row[2] for row in rows),
                        }
                    )
                except (ValueError, ZeroDivisionError):
                    pass
            self.log_metrics(metrics, step=max(self._last_step, 0))

    def _atexit(self):
        if self.run_id:
            self.finish(state='failed', timeout=1)
