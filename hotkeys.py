"""Runtime Hyprland hotkeys and a tiny Unix-datagram command channel.

The bot does not edit Omarchy's persistent Lua config.  It registers F8-F12 at
runtime with ``hyprctl eval`` and removes them again on shutdown.  Each binding
runs ``hotkey.sh``, which sends one short datagram to the bot's runtime socket
with socat.  The main loop polls the socket, so no extra process is kept alive
inside the bot for key handling.
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional


def runtime_controls_dir() -> str:
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/emoji-bot-{os.getuid()}"
    return os.path.join(base, "emoji-bot")


class Hotkeys:
    COMMANDS = {
        "F8": ("toggle", "arm or disarm paddle control"),
        "F9": ("debug", "toggle the debug preview"),
        "F10": ("recalibrate", "recalibrate window region and touch"),
        "F11": ("autorestart", "toggle automatic Play again"),
        "F12": ("stop", "emergency stop and release touch"),
    }

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        directory: Optional[str] = None,
    ) -> None:
        self.log = logger or logging.getLogger(__name__)
        self.directory = directory or runtime_controls_dir()
        self.socket_path = os.path.join(self.directory, "hotkeys.sock")
        self.hook_path = str(Path(__file__).with_name("hotkey.sh"))
        self._sock: Optional[socket.socket] = None
        self._queue: list[str] = []
        self._lock = threading.Lock()
        self._closed = True
        self._bound: list[str] = []

    # ------------------------------------------------------------------ setup
    def start(self) -> bool:
        try:
            os.makedirs(self.directory, mode=0o700, exist_ok=True)
            os.chmod(self.directory, 0o700)
        except OSError as exc:
            self.log.warning("cannot create hotkey runtime directory: %s", exc)
            return False
        try:
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sock.bind(self.socket_path)
            os.chmod(self.socket_path, 0o600)
            sock.setblocking(False)
        except OSError as exc:
            self.log.warning("cannot create hotkey socket: %s", exc)
            return False
        self._sock = sock
        self._closed = False

        if not shutil.which("socat"):
            self.log.warning("socat not found; hotkeys will not work")
            return True
        if not os.path.exists(self.hook_path):
            self.log.warning("hotkey helper missing: %s", self.hook_path)
            return True

        for key, (command, description) in self.COMMANDS.items():
            if not self._bind(key, f"Emoji bot: {description}", command):
                self.log.warning("could not bind %s", key)
        self.log.info("hotkeys: F8 arm, F9 debug, F10 recalibrate, F11 restart, F12 stop")
        return True

    def _bind(self, key: str, description: str, command: str) -> bool:
        quoted_hook = _lua_quote(self.hook_path)
        quoted_socket = _lua_quote(self.socket_path)
        quoted_command = _lua_quote(command)
        code = (
            f'o.rebind("{key}", "{_lua_quote(description)}", '
            f'"{quoted_hook} {quoted_socket} {quoted_command}")'
        )
        try:
            result = subprocess.run(
                ["hyprctl", "eval", code],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.log.warning("hyprctl eval failed for %s: %s", key, exc)
            return False
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0 or "error" in output.lower():
            self.log.warning("could not bind %s: %s", key, output.strip())
            return False
        self._bound.append(key)
        return True

    def _unbind(self, key: str) -> None:
        try:
            subprocess.run(
                ["hyprctl", "eval", f'hl.unbind("{key}")'],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

    # ------------------------------------------------------------------- loop
    def _receive(self) -> None:
        if self._sock is not None:
            while True:
                try:
                    data = self._sock.recv(256)
                except BlockingIOError:
                    break
                except OSError:
                    break
                if not data:
                    break
                command = data.decode("utf-8", "replace").strip().split()[0:1]
                if command:
                    with self._lock:
                        self._queue.append(command[0])

    def poll(self) -> list[str]:
        self._receive()
        with self._lock:
            commands = self._queue
            self._queue = []
        return commands

    def poll_stop(self) -> bool:
        """Consume emergency stops and leave other commands for the main loop."""
        self._receive()
        with self._lock:
            if "stop" not in self._queue:
                return False
            # Commands sent before F12 must not rearm or restart calibration.
            last_stop = len(self._queue) - 1 - self._queue[::-1].index("stop")
            del self._queue[:last_stop + 1]
            return True

    @property
    def bound_keys(self) -> list[str]:
        return list(self._bound)

    def close(self) -> None:
        self._closed = True
        for key in self._bound:
            self._unbind(key)
        self._bound.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        try:
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
        except OSError:
            pass

    def wait_for_command(self, timeout: float = 0.2) -> list[str]:
        """Block briefly and return commands (used when no frame is coming)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            commands = self.poll()
            if commands:
                return commands
            time.sleep(0.01)
        return self.poll()


def _lua_quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')
