#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    printf 'usage: %s SOURCE_ENV\n' "$0" >&2
    exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SOURCE=$1
TARGET=${FABRYKA_ENV_PATH:-${HOME:-/root}/.config/pretraining/fabryka.env}
source "$ROOT/tools/fabryka_env.sh"

if [[ -L "$SOURCE" || ! -f "$SOURCE" ]]; then
    printf 'Fabryka env source must be a regular file: %s\n' "$SOURCE" >&2
    exit 1
fi

(
    unset FABRYKA_API_KEY FABRYKA_API_URL FABRYKA_ENV_FILE
    load_fabryka_env "$ROOT" "$SOURCE"
)

install -d -m 700 "$(dirname "$TARGET")"
install -m 600 "$SOURCE" "$TARGET"
if ! fabryka_env_check_permissions "$TARGET"; then
    rm -f "$TARGET"
    printf 'removed insecure Fabryka env target: %s\n' "$TARGET" >&2
    exit 1
fi
printf 'installed Fabryka env at %s with mode 0600\n' "$TARGET"
