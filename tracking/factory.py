"""Construct optional tracking adapters without importing them by default."""

from pathlib import Path

from .noop import NoOpTracker


BACKENDS = {'none', 'fabryka'}


def create_tracker(
    backend,
    *,
    out_dir,
    project,
    name,
    config,
    experiment='',
    saved_state=None,
    initial_step=0,
):
    backend = (backend or 'none').lower()
    if backend not in BACKENDS:
        choices = ', '.join(sorted(BACKENDS))
        raise ValueError(f'unknown tracking backend {backend!r}; choose one of: {choices}')

    if saved_state is not None:
        if not isinstance(saved_state, dict) or saved_state.get('version') != 1:
            raise ValueError('unsupported tracking checkpoint state')
        saved_backend = saved_state.get('backend')
        if backend != 'none' and saved_backend != backend:
            raise ValueError(
                f'checkpoint tracking backend {saved_backend!r} does not match {backend!r}'
            )

    if backend == 'none':
        return NoOpTracker(saved_state)

    if backend == 'fabryka':
        from .fabryka import FabrykaTracker

        tracker = FabrykaTracker(
            spool_dir=Path(out_dir) / '.tracking' / 'fabryka' / 'spool',
        )
        return tracker.start(
            project=project,
            name=name,
            config=config,
            experiment=experiment or None,
            resume_state=(saved_state or {}).get('data'),
            initial_step=initial_step,
            note='Pollock training metrics; checkpoints remain on the training host.',
        )

    raise AssertionError('unreachable')
