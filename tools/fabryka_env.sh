#!/usr/bin/env bash

# Safe parser for the two supported Fabryka environment variables. This file is
# sourced by launch scripts; it never prints variable values.

fabryka_env_default_path() {
    local root=$1
    if [[ -n "${FABRYKA_ENV_FILE:-}" ]]; then
        printf '%s\n' "$FABRYKA_ENV_FILE"
    elif [[ -n "${HOME:-}" && -f "$HOME/.config/pretraining/fabryka.env" ]]; then
        printf '%s\n' "$HOME/.config/pretraining/fabryka.env"
    else
        printf '%s\n' "$root/secrets/fabryka.env"
    fi
}

fabryka_env_check_permissions() {
    local path=$1
    local mode
    if mode=$(stat -c '%a' "$path" 2>/dev/null); then
        :
    elif mode=$(stat -f '%Lp' "$path" 2>/dev/null); then
        :
    else
        printf 'cannot inspect Fabryka env permissions: %s\n' "$path" >&2
        return 1
    fi
    local numeric_mode=$((8#$mode))
    if (( numeric_mode & 63 )); then
        printf 'Fabryka env must not be accessible by group or others: %s\n' "$path" >&2
        return 1
    fi
}

load_fabryka_env() {
    local root=$1
    local explicit_path=${2:-}
    if [[ -n "${FABRYKA_API_KEY:-}" && -z "$explicit_path" ]]; then
        export FABRYKA_API_KEY
        export FABRYKA_API_URL="${FABRYKA_API_URL:-https://track.fabryka.ai}"
        return 0
    fi

    local path
    path=${explicit_path:-$(fabryka_env_default_path "$root")}
    if [[ -L "$path" ]]; then
        printf 'refusing symlinked Fabryka env: %s\n' "$path" >&2
        return 1
    fi
    if [[ ! -f "$path" ]]; then
        printf 'Fabryka env does not exist: %s\n' "$path" >&2
        return 1
    fi
    fabryka_env_check_permissions "$path"

    local line key value first last
    while IFS= read -r line || [[ -n "$line" ]]; do
        line=${line%$'\r'}
        case "$line" in
            ''|'#'*) continue ;;
        esac
        if [[ "$line" != *=* ]]; then
            printf 'invalid Fabryka env line in %s\n' "$path" >&2
            return 1
        fi
        key=${line%%=*}
        value=${line#*=}
        case "$key" in
            FABRYKA_API_KEY|FABRYKA_API_URL) ;;
            *)
                printf 'unsupported Fabryka env key in %s: %s\n' "$path" "$key" >&2
                return 1
                ;;
        esac
        if (( ${#value} >= 2 )); then
            first=${value:0:1}
            last=${value: -1}
            if [[ "$first" == '"' && "$last" == '"' ]] \
                || [[ "$first" == "'" && "$last" == "'" ]]; then
                value=${value:1:${#value}-2}
            elif [[ "$first" == '"' || "$first" == "'" \
                || "$last" == '"' || "$last" == "'" ]]; then
                printf 'unbalanced quotes in Fabryka env: %s\n' "$path" >&2
                return 1
            fi
        fi
        printf -v "$key" '%s' "$value"
        export "$key"
    done < "$path"

    if [[ -z "${FABRYKA_API_KEY:-}" ]]; then
        printf 'FABRYKA_API_KEY is empty in %s\n' "$path" >&2
        return 1
    fi
    export FABRYKA_API_URL="${FABRYKA_API_URL:-https://track.fabryka.ai}"
}
