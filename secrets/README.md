# Local secrets

`fabryka.env` is the local, ignored credential file. Fill only
`FABRYKA_API_KEY`; change `FABRYKA_API_URL` only when Fabryka provides another
endpoint.

The file must stay mode `0600`. It is not part of the source/staging manifest
and must never be attached to notes, logs, checkpoints, or support reports.

Runpod network volumes do not preserve restrictive POSIX modes in the verified
environment: a requested `0600` file was exposed as `0666`. Never store the
plaintext credential on the mounted volume.

For persistent use, create a managed Runpod Secret in the console and map it to
the Pod's `FABRYKA_API_KEY` environment variable. The management REST/MCP API
does not expose secret creation.

For a temporary Pod, transfer the file without displaying it and run
`tools/install_fabryka_env.sh SOURCE_FILE`. The default target is
`$HOME/.config/pretraining/fabryka.env` on the Pod's ephemeral container disk. The
installer validates allowed keys and effective permissions without printing
values; if the target filesystem does not honor `0600`, it removes the target
and fails.
