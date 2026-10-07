#!/usr/bin/env python3
"""Send one labeled run through the live Fabryka adapter."""

import os
import sys
import math
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tracking.fabryka import FabrykaTracker


def main():
    if not os.environ.get('FABRYKA_API_KEY'):
        print('FABRYKA_API_KEY is unset; no network request was made.', file=sys.stderr)
        return 2

    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    spool_dir = (
        Path(os.environ.get('TRAIN_OUT_DIR', PROJECT_ROOT / 'out-tracking-test'))
        / '.tracking'
        / 'fabryka'
        / f'connection-test-{timestamp}'
    )
    tracker = FabrykaTracker(spool_dir=spool_dir).start(
        project='pollock',
        name=f'connection-test-{timestamp}',
        experiment='fabryka-connectivity',
        config={'connection_test': True},
        note='Disposable connectivity test; no model or corpus data is included.',
    )
    if not tracker.run_id:
        print(
            f'Fabryka connection test could not start ({tracker.last_error}).',
            file=sys.stderr,
        )
        return 1

    run_url = f'{tracker.api_url}/run/{tracker.run_id}'
    for step, train_loss, val_loss, tokens in [
        (0, 2.0, 2.1, 0),
        (1, 1.5, 1.7, 491_520),
        (2, 1.2, 1.4, 983_040),
    ]:
        tracker.log_metrics(
            {
                'train/loss': train_loss,
                'val/loss': val_loss,
                'val/perplexity': math.exp(val_loss),
                'training/tokens_seen': tokens,
                'throughput/tokens_sec': 1.0,
            },
            step=step,
        )
    tracker.log_message('Fabryka connection test')
    tracker.finish(timeout=10)

    pending = list(spool_dir.glob('*.jsonl'))
    if tracker.last_error or pending:
        print(
            'Fabryka connection test failed: '
            f'{tracker.last_error or "events remained queued"}; '
            f'{len(pending)} event(s) remain in {spool_dir}',
            file=sys.stderr,
        )
        return 1

    try:
        spool_dir.rmdir()
    except OSError:
        pass
    print(f'Fabryka connection test passed: {run_url}')
    print('The completed test run is publicly readable.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
