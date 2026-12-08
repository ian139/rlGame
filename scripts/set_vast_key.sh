#!/usr/bin/env bash
# Store a Vast.ai API key where the official `vastai` CLI and SDK read it
# (~/.config/vastai/vast_api_key, or $XDG_CONFIG_HOME/vastai/vast_api_key).
# The key is read without echo so it never lands in shell history or the repo.
set -euo pipefail

key_dir="${XDG_CONFIG_HOME:-$HOME/.config}/vastai"
key_file="$key_dir/vast_api_key"

if [[ -t 0 ]]; then
  read -rsp "Vast.ai API key (https://cloud.vast.ai/manage-keys/): " key
  echo
else
  read -r key
fi
key="${key//[[:space:]]/}"
[[ -n "$key" ]] || { echo "error: empty key" >&2; exit 1; }

mkdir -p "$key_dir"
chmod 700 "$key_dir"
umask 077
printf '%s' "$key" >"$key_file"
chmod 600 "$key_file"
echo "Saved to $key_file"
