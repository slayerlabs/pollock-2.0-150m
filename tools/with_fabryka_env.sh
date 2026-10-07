#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/tools/fabryka_env.sh"

if (( $# == 0 )); then
    printf 'usage: %s COMMAND [ARG ...]\n' "$0" >&2
    exit 2
fi

load_fabryka_env "$ROOT"
exec "$@"
