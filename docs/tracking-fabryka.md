# Fabryka Track adapter

`tracking/fabryka.py` is an optional, dependency-free adapter for the current
[Fabryka Track](https://track.fabryka.ai) event API. Nothing imports it unless
`tracking_backend = 'fabryka'` is selected.

Generate an account API key and place it in the ignored local file
`secrets/fabryka.env`. This file is created empty with mode `0600`; fill the
value without sending it through chat, logs, or shell history:

```sh
$EDITOR secrets/fabryka.env
tools/with_fabryka_env.sh \
  python train.py config/train_pollock.py config/tracking_fabryka.py
```

The safe loader accepts only `FABRYKA_API_URL` and `FABRYKA_API_KEY`, rejects
symlinks and group/world-readable files, and never prints either value. Runpod
network volumes do not preserve restrictive POSIX modes in the verified
environment, so a plaintext credential must not be stored there. For persistent
use, create a managed Runpod Secret in the console and inject it as
`FABRYKA_API_KEY`; the management REST/MCP API cannot create secrets. For one
temporary Pod, `tools/install_fabryka_env.sh SOURCE_ENV` installs to
`$HOME/.config/pretraining/fabryka.env` on ephemeral container storage. The
installer verifies the effective mode and removes the target if `0600` is not
honored. The guarded launcher accepts either the injected variable or this
ephemeral file, including inside its tmux command.

## Connection smoke test

Test the live API without loading the model or corpus:

```sh
tools/with_fabryka_env.sh python tools/test_fabryka.py
```

`FABRYKA_API_URL` is optional and defaults to `https://track.fabryka.ai`. A
successful test uploads one labeled run with three representative metric steps,
including training loss, validation loss, perplexity, tokens, and throughput. It
then verifies that its durable spool is empty and prints the run URL. A failed
test reports only the exception class and keeps unsent events under
`out-tracking-test/.tracking/fabryka/` for inspection. The key is never printed
or stored there.

The smoke test finishes its run, so that test run is publicly readable under the
current Fabryka visibility behavior.

The adapter sends `run.init`, `run.metrics`, `run.log`, and `run.finish` events
from DDP rank 0. It atomically writes every event beneath
`OUT_DIR/.tracking/fabryka/spool/` before attempting an upload. Network failures
do not interrupt training, and unchanged events retain their UUID across retries.
The API key is never stored in the spool or checkpoint.

Metrics include training and validation losses, validation perplexity and bits
per byte, tokens, throughput, both optimizer learning rates, gradient norm,
global parameter norm, the exact combined Muon and AdamW update norm,
update-to-parameter ratio, MFU, checkpoint counters, heartbeat, and available
GPU telemetry. Model checkpoints and corpus artifacts are not uploaded.

The adapter's checkpoint state contains only its backend name, state version, and
remote run UUID. Resume therefore continues the same metric series.

## Visibility limitation

The current Fabryka backend creates SDK runs that become publicly readable after
`run.finish`. Its visibility endpoint supports completed Studio runs, not SDK
runs. The adapter is therefore opt-in and must not be enabled when completed
metric curves need to remain private.
