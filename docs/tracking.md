# Experiment tracking adapters

The training loop depends only on the small interface in `tracking/base.py`.
Tracking is disabled by default through the built-in `NoOpTracker`, so training
requires no tracking service, credential, SDK, or network connection.

Select integrations by composing a backend config after a training recipe:

```sh
python train.py config/train_pollock.py config/tracking_fabryka.py
```

The generic configuration surface is:

- `tracking_backend`: adapter name, or `none`
- `tracking_project`: logical project name
- `tracking_run_name`: display name for this run
- `tracking_experiment`: optional group or experiment name

`train.py` calls only `log_metrics`, `checkpoint`, `finish`, `state_dict`, and
`status_message`. Backend selection and lazy imports live in
`tracking/factory.py`. A checkpoint stores a versioned `tracking_state`; disabling
tracking during one resumed process preserves that state rather than erasing the
remote run identity.

To add another service, implement `Tracker`, keep all service credentials and
protocol details in its adapter module, and register a lazy constructor in the
factory. The core training loop and recipe configs should not import that SDK or
refer to its environment variables. One deliberate exception: when
`tracking_backend = 'fabryka'`, `train.py` fails fast if `FABRYKA_API_KEY` is
unset, before corpus hashing and model construction, so a production run cannot
fall back to local spool-only tracking unnoticed.

See [Fabryka Track](tracking-fabryka.md) for the included optional adapter.
