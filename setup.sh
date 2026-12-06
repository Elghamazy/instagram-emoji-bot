#!/usr/bin/env bash
# One-time setup for the Instagram emoji bot.
#
# Installs the few host tools that are missing, creates the Python virtual
# environment, installs the root-owned Waydroid touch helper as a systemd
# service, and (optionally) enables the uinput fallback for the current user.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="emoji-bot-input.service"
SERVICE_PATH="/etc/systemd/system/${SERVICE_NAME}"
UDEV_RULE="/etc/udev/rules.d/99-emoji-bot-uinput.rules"
VENV="${PROJECT_DIR}/.venv"
USER_NAME="$(id -un)"
GROUP_NAME="$(id -gn)"

say() { printf '\n==> %s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  sed -n '2,8p' "$0"
  printf '\nUsage: ./setup.sh [--skip-deps] [--skip-service] [--skip-uinput]\n'
  exit 0
fi

SKIP_DEPS=0
SKIP_SERVICE=0
SKIP_UINPUT=0
for arg in "$@"; do
  case "$arg" in
    --skip-deps) SKIP_DEPS=1 ;;
    --skip-service) SKIP_SERVICE=1 ;;
    --skip-uinput) SKIP_UINPUT=1 ;;
    *) die "unknown option: $arg" ;;
  esac
done

need_sudo() {
  command -v sudo >/dev/null 2>&1 || die "sudo is required"
  sudo -n true 2>/dev/null || die "passwordless sudo is required by this script"
}

if [[ "${SKIP_DEPS}" -eq 0 ]]; then
  missing=()
  for command in wf-recorder ffmpeg grim socat adb python3; do
    command -v "$command" >/dev/null 2>&1 || missing+=("$command")
  done
  if ((${#missing[@]})); then
    say "installing missing host tools: ${missing[*]}"
    if command -v pacman >/dev/null 2>&1; then
      need_sudo
      packages=()
      for command in "${missing[@]}"; do
        case "$command" in
          wf-recorder) packages+=(wf-recorder) ;;
          ffmpeg) packages+=(ffmpeg) ;;
          grim) packages+=(grim) ;;
          socat) packages+=(socat) ;;
          adb) packages+=(android-tools) ;;
          python3) packages+=(python) ;;
        esac
      done
      sudo pacman -S --needed --noconfirm "${packages[@]}"
    else
      die "missing ${missing[*]}; install them with your package manager"
    fi
  else
    say "host tools already installed"
  fi
fi

say "creating Python virtual environment"
if [[ ! -x "${VENV}/bin/python" ]]; then
  python3 -m venv "${VENV}"
fi
"${VENV}/bin/python" -m pip install --upgrade pip >/dev/null
"${VENV}/bin/python" -m pip install -r "${PROJECT_DIR}/requirements.txt"
chmod +x "${PROJECT_DIR}/hotkey.sh" "${PROJECT_DIR}/input_helper.py" \
  "${PROJECT_DIR}/main.py" "${PROJECT_DIR}/setup.sh" 2>/dev/null || true

if [[ "${SKIP_SERVICE}" -eq 0 ]]; then
  say "installing Waydroid touch helper service"
  need_sudo
  sudo tee "${SERVICE_PATH}" >/dev/null <<EOF
[Unit]
Description=Emoji bot Waydroid touch injector
Documentation=file://${PROJECT_DIR}/README.md
After=local-fs.target

[Service]
Type=simple
Environment=PYTHONUNBUFFERED=1
ExecStart=${VENV}/bin/python ${PROJECT_DIR}/input_helper.py --socket /run/emoji-bot/input.sock --group ${GROUP_NAME} --watchdog-ms 600
Restart=always
RestartSec=2
RuntimeDirectory=emoji-bot
RuntimeDirectoryMode=0755
SyslogIdentifier=emoji-bot-input

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable --now "${SERVICE_NAME}"
  sleep 1
  if ! sudo systemctl is-active --quiet "${SERVICE_NAME}"; then
    warn "helper service is not active; recent log:"
    sudo journalctl -u "${SERVICE_NAME}" -n 20 --no-pager || true
  fi
  say "checking helper socket"
  if "${VENV}/bin/python" - <<'PY'
import socket
import sys
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.settimeout(2.0)
try:
    sock.connect("/run/emoji-bot/input.sock")
    sock.sendall(b"ping\n")
    reply = sock.recv(64).strip()
except OSError as exc:
    print(f"helper not reachable: {exc}")
    sys.exit(1)
finally:
    sock.close()
if reply != b"ok":
    print(f"unexpected helper reply: {reply!r}")
    sys.exit(1)
print("helper socket OK")
PY
  then
    say "helper is ready"
  else
    warn "helper socket check failed; the bot can still start in observation mode"
  fi
else
  say "skipping helper service installation"
fi

if [[ "${SKIP_UINPUT}" -eq 0 ]]; then
  say "enabling the optional uinput fallback"
  if [[ ! -e /dev/uinput ]]; then
    need_sudo
    sudo modprobe uinput 2>/dev/null || warn "could not load the uinput module"
  fi
  if [[ -e /dev/uinput ]]; then
    need_sudo
    printf 'KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", GROUP="%s"\n' \
      "${GROUP_NAME}" | sudo tee "${UDEV_RULE}" >/dev/null
    sudo udevadm control --reload-rules
    sudo udevadm trigger --name-match=uinput || true
    if [[ -r /dev/uinput && -w /dev/uinput ]]; then
      say "uinput fallback is available to ${USER_NAME}"
    else
      warn "/dev/uinput is not writable yet; a re-login may be needed"
    fi
  else
    warn "uinput is not available; the helper backend is still the primary path"
  fi
else
  say "skipping uinput fallback setup"
fi

say "running the test suite"
"${VENV}/bin/python" -m unittest discover -s "${PROJECT_DIR}/tests" -v

cat <<EOF

Setup complete.

  1. Open the Instagram emoji game in Waydroid on the right side.
  2. Start the bot in observation mode:

       ${VENV}/bin/python ${PROJECT_DIR}/main.py

  3. Press F8 to arm, F9 for the debug preview, F10 to recalibrate,
     F11 to toggle auto-restart and F12 for an emergency stop.

The bot starts untouched (observation only) and auto-restart is off by default.
EOF
