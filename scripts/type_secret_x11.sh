#!/usr/bin/env bash
# Type the contents of a local secret file into an X11 window field on a fleet box, over SSH stdin
# (never on a command line, never in a log, never written on the box). It does not delete the file:
# the caller deletes the secret files only after the whole sign-in has succeeded.
#
#   scripts/type_secret_x11.sh HOST PORT FILE X Y [DISPLAY=:99]
#
# Clicks (X, Y) on the display, clears the field, types the file's first line. Exit 0 only when the
# remote typing command succeeded. SSH_BIN overrides ssh (tests).
set -euo pipefail
HOST=${1:?HOST}; PORT=${2:?PORT}; FILE=${3:?FILE}; X=${4:?X}; Y=${5:?Y}; DISP=${6:-:99}
SSH_BIN=${SSH_BIN:-ssh}
SSH_KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519_vast}
[[ -s "$FILE" ]] || { echo "secret file missing or empty: $FILE" >&2; exit 1; }
head -n 1 "$FILE" | tr -d '\r\n' | "$SSH_BIN" -i "$SSH_KEY" -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o LogLevel=ERROR "root@$HOST" \
  "export DISPLAY=$DISP; xdotool mousemove $X $Y click 1 && sleep 0.4 && xdotool key ctrl+a BackSpace && xdotool type --delay 40 --file -"
