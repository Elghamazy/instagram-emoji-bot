#!/bin/sh
# Send one hotkey command to the running bot.  Invoked by a runtime Hyprland
# binding: hotkey.sh SOCKET COMMAND
set -u
socket=${1:-}
command=${2:-}
[ -n "$socket" ] && [ -n "$command" ] || exit 2
printf '%s' "$command" | socat -u STDIN "UNIX-SENDTO:$socket" >/dev/null 2>&1
