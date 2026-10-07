#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    printf 'usage: %s <user@host> <ssh-port> <remote-project-root>\n' "$0" >&2
    exit 2
fi

ROOT=${TRAIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
LOCAL_PYTHON=${TRAIN_LOCAL_PYTHON:-python3}
SSH_KEY=${TRAIN_SSH_KEY:-"$HOME/.ssh/runpod"}
REMOTE_HOST=$1
SSH_PORT=$2
REMOTE_ROOT=$3
BUNDLE_REL=data/screening_500m_gollem_v5
BUNDLE=$ROOT/$BUNDLE_REL

if [[ ! "$REMOTE_HOST" =~ ^[A-Za-z0-9._-]+@[A-Za-z0-9][A-Za-z0-9.-]*$ && ! "$REMOTE_HOST" =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ ]]; then
    printf 'invalid SSH host: %s\n' "$REMOTE_HOST" >&2
    exit 2
fi
if [[ ! "$SSH_PORT" =~ ^[0-9]{1,5}$ ]] || (( 10#$SSH_PORT < 1 || 10#$SSH_PORT > 65535 )); then
    printf 'invalid SSH port: %s\n' "$SSH_PORT" >&2
    exit 2
fi
if [[ ! "$REMOTE_ROOT" =~ ^/[A-Za-z0-9._/-]+$ ]]; then
    printf 'remote project root must be an absolute shell-safe path: %s\n' "$REMOTE_ROOT" >&2
    exit 2
fi
if [[ ! -f "$SSH_KEY" ]]; then
    printf 'SSH key does not exist: %s\n' "$SSH_KEY" >&2
    exit 1
fi
if [[ ! -d "$BUNDLE" ]]; then
    printf 'screening bundle does not exist: %s\n' "$BUNDLE" >&2
    exit 1
fi

"$LOCAL_PYTHON" "$ROOT/tools/validate_screening_bundle.py" \
    --root "$ROOT" \
    --output "$BUNDLE/verification.json" >/dev/null

ssh_args=(
    -i "$SSH_KEY"
    -o IdentitiesOnly=yes
    -o BatchMode=yes
    -o StrictHostKeyChecking=accept-new
    -p "$SSH_PORT"
)
scp_args=(
    -i "$SSH_KEY"
    -o IdentitiesOnly=yes
    -o BatchMode=yes
    -o StrictHostKeyChecking=accept-new
    -P "$SSH_PORT"
)

/usr/bin/ssh "${ssh_args[@]}" "$REMOTE_HOST" \
    "test -f '$REMOTE_ROOT/tools/validate_screening_bundle.py' && test ! -e '$REMOTE_ROOT/$BUNDLE_REL' && mkdir -p '$REMOTE_ROOT/data'"
/usr/bin/scp "${scp_args[@]}" -r "$BUNDLE" "$REMOTE_HOST:$REMOTE_ROOT/data/"
/usr/bin/ssh "${ssh_args[@]}" "$REMOTE_HOST" \
    "python3 '$REMOTE_ROOT/tools/validate_screening_bundle.py' --root '$REMOTE_ROOT' --output '$REMOTE_ROOT/$BUNDLE_REL/verification.json'"
