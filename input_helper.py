#!/usr/bin/env python3
"""Privileged Waydroid touch injector.

Waydroid exposes input devices to the Android container as FIFOs under
``/dev/input``.  The touch FIFO (``wl_touch_events``) is normally created and
removed dynamically by the Waydroid compositor, so a user process cannot rely
on it existing.  This small daemon runs as root, creates the FIFO inside the
Android mount namespace (via ``/proc/<system_server>/root``), and writes Linux
``input_event`` records into it.

It exposes only a narrow Unix-socket API (one command per line)::

    down X Y
    move X Y
    up
    tap X Y [MILLISECONDS]
    ping
    status

Coordinates are raw Waydroid tablet coordinates (0..663, 0..717), not Android
logical coordinates.  Events are stamped with CLOCK_MONOTONIC; Android's input
dispatcher drops events with stale timestamps, which is why this matters.

A watchdog releases the touch if the client disappears or stops sending
commands while a finger is down.
"""

from __future__ import annotations

import argparse
import grp
import json
import logging
import os
import signal
import socket
import stat
import struct
import sys
import threading
import time
from typing import Optional

EV_SYN = 0
EV_ABS = 3

ABS_MT_SLOT = 0x2F
ABS_MT_POSITION_X = 0x35
ABS_MT_POSITION_Y = 0x36
ABS_MT_TRACKING_ID = 0x39
ABS_MT_PRESSURE = 0x3A

RAW_MAX_X = 663
RAW_MAX_Y = 717

LOG = logging.getLogger("emoji-bot-input")


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def find_system_server() -> Optional[int]:
    """Find the Android system_server running inside the Waydroid container."""
    candidates: list[tuple[int, bool]] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        cmdline = _read_text(f"/proc/{pid}/cmdline")
        first = cmdline.split("\x00", 1)[0].strip()
        if first != "system_server":
            continue
        cgroup = _read_text(f"/proc/{pid}/cgroup")
        root_ok = os.path.exists(f"/proc/{pid}/root/system/build.prop")
        in_waydroid = "waydroid" in cgroup.lower() or root_ok
        if in_waydroid:
            candidates.append((pid, "waydroid" in cgroup.lower()))
    if not candidates:
        return None
    # Prefer the process whose cgroup explicitly says waydroid.
    candidates.sort(key=lambda item: (not item[1], item[0]))
    return candidates[0][0]


class TouchInjector:
    """Owns the FIFO fd and serializes multimodal touch events."""

    def __init__(self, watchdog_s: float = 0.6) -> None:
        self.watchdog_s = float(watchdog_s)
        self._lock = threading.RLock()
        self._fd: Optional[int] = None
        self._pid: Optional[int] = None
        self._down = False
        self._tracking_id = 0
        self._last_command = 0.0
        self._x = RAW_MAX_X // 2
        self._y = RAW_MAX_Y // 2
        self._last_error: Optional[str] = None
        self._closed = False
        self._fifo_ready_at = 0.0

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        threading.Thread(target=self._manager_loop, name="fifo-manager", daemon=True).start()
        threading.Thread(target=self._watchdog_loop, name="watchdog", daemon=True).start()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._detach_locked()

    # ---------------------------------------------------------------- status
    @property
    def ready(self) -> bool:
        return self._fd is not None and time.monotonic() >= self._fifo_ready_at

    def status(self) -> dict:
        with self._lock:
            ready_in = max(0.0, self._fifo_ready_at - time.monotonic())
            return {
                "pid": os.getpid(),
                "system_server": self._pid,
                "fd": self._fd is not None,
                "ready": self.ready,
                "ready_in_ms": round(ready_in * 1000.0),
                "down": self._down,
                "tracking_id": self._tracking_id,
                "x": self._x,
                "y": self._y,
                "watchdog_ms": int(self.watchdog_s * 1000),
                "error": self._last_error,
            }

    # --------------------------------------------------------------- commands
    def down(self, x: int, y: int) -> None:
        with self._lock:
            self._x = max(0, min(RAW_MAX_X, int(x)))
            self._y = max(0, min(RAW_MAX_Y, int(y)))
            self._last_command = time.monotonic()
            if self._fd is None:
                self._last_error = "no touch fifo"
                return
            if not self.ready:
                # Events written before Android's InputReader opens the FIFO
                # would sit in the pipe and be delivered later as a stale,
                # stuck touch.  Refuse until enumeration has settled.
                return
            if self._down:
                self._write_move_locked()
                return
            self._tracking_id = (self._tracking_id + 1) % 0x7FFFFFFF
            self._down = self._write(
                [
                    (EV_ABS, ABS_MT_SLOT, 0),
                    (EV_ABS, ABS_MT_TRACKING_ID, self._tracking_id),
                    (EV_ABS, ABS_MT_POSITION_X, self._x),
                    (EV_ABS, ABS_MT_POSITION_Y, self._y),
                    (EV_ABS, ABS_MT_PRESSURE, 50),
                    (EV_SYN, 0, 0),
                ]
            )

    def move(self, x: int, y: int) -> None:
        with self._lock:
            self._x = max(0, min(RAW_MAX_X, int(x)))
            self._y = max(0, min(RAW_MAX_Y, int(y)))
            self._last_command = time.monotonic()
            if self._fd is None or not self.ready:
                return
            if not self._down:
                # A down request may have been rejected while InputReader was
                # still enumerating the FIFO.  The controller believes the
                # finger is down and will only send moves, so recover by
                # starting the touch on the first move after enumeration.
                self.down(self._x, self._y)
                return
            self._write_move_locked()

    def up(self) -> None:
        with self._lock:
            self._release_locked()
            if self._down:
                # The FIFO was full; retry on the next watchdog tick.
                self._last_command = 0.0

    def tap(self, x: int, y: int, duration_ms: int = 80) -> None:
        with self._lock:
            self._release_locked()
            self.down(x, y)
            duration = max(0.02, min(1.0, float(duration_ms) / 1000.0))
        time.sleep(duration)
        with self._lock:
            self._release_locked()
            self._last_command = time.monotonic()

    # ---------------------------------------------------------------- internals
    def _write_move_locked(self) -> None:
        self._write(
            [
                (EV_ABS, ABS_MT_SLOT, 0),
                (EV_ABS, ABS_MT_POSITION_X, self._x),
                (EV_ABS, ABS_MT_POSITION_Y, self._y),
                (EV_SYN, 0, 0),
            ]
        )

    def _release_locked(self) -> None:
        if not self._down or self._fd is None:
            self._down = False
            return
        released = self._write(
            [
                (EV_ABS, ABS_MT_SLOT, 0),
                (EV_ABS, ABS_MT_TRACKING_ID, -1),
                (EV_SYN, 0, 0),
            ]
        )
        if released:
            self._down = False

    @staticmethod
    def _event(kind: int, code: int, value: int) -> bytes:
        now_ns = time.monotonic_ns()
        sec = now_ns // 1_000_000_000
        usec = (now_ns % 1_000_000_000) // 1000
        return struct.pack("<qqHHi", sec, usec, kind, code, value)

    def _write(self, events: list[tuple[int, int, int]]) -> bool:
        if self._fd is None:
            return False
        payload = b"".join(self._event(kind, code, value) for kind, code, value in events)
        try:
            os.write(self._fd, payload)
        except BlockingIOError:
            # Android may stop reading while Waydroid removes the device.
            # Keep the watchdog and FIFO manager free to release or reattach.
            return False
        except OSError as exc:
            self._last_error = f"write failed: {exc}"
            LOG.error("FIFO write failed: %s; will reattach", exc)
            self._close_fifo_locked()
            return False
        return True

    def _watchdog_loop(self) -> None:
        while not self._closed:
            time.sleep(0.05)
            with self._lock:
                if self._down and time.monotonic() - self._last_command > self.watchdog_s:
                    self._release_locked()
                    if not self._down:
                        LOG.warning("touch watchdog released a stuck touch")

    def _manager_loop(self) -> None:
        while not self._closed:
            pid = find_system_server()
            with self._lock:
                if self._closed:
                    return
                if pid is None:
                    self._detach_locked()
                else:
                    path = f"/proc/{pid}/root/dev/input/wl_touch_events"
                    self._refresh_attachment_locked(pid, path)
            time.sleep(1.5)

    def _close_fifo_locked(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
        self._fd = None
        self._pid = None
        self._down = False
        self._fifo_ready_at = 0.0

    def _detach_locked(self) -> None:
        self._release_locked()
        self._close_fifo_locked()

    def _refresh_attachment_locked(self, pid: int, path: str) -> None:
        if self._fd is not None and self._pid == pid:
            try:
                if os.path.samestat(os.fstat(self._fd), os.stat(path)):
                    return
            except OSError:
                pass
        self._detach_locked()
        created = False
        try:
            st = os.stat(path)
            if not stat.S_ISFIFO(st.st_mode):
                self._last_error = f"{path} exists but is not a FIFO"
                LOG.error("%s exists but is not a FIFO", path)
                return
            os.chmod(path, 0o666)
        except FileNotFoundError:
            try:
                os.mkfifo(path, 0o666)
                os.chmod(path, 0o666)
                created = True
            except OSError as exc:
                self._last_error = f"mkfifo failed: {exc}"
                LOG.error("could not create %s: %s", path, exc)
                return
        except OSError as exc:
            self._last_error = f"stat failed: {exc}"
            LOG.error("could not inspect %s: %s", path, exc)
            return

        try:
            fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        except OSError as exc:
            self._last_error = f"open failed: {exc}"
            LOG.error("could not open %s: %s", path, exc)
            return

        self._fd = fd
        self._pid = pid
        self._last_error = None
        self._fifo_ready_at = time.monotonic() + (0.35 if created else 0.0)
        self._down = False
        LOG.info(
            "%s touch FIFO for system_server %d (%s)",
            "created" if created else "opened",
            pid,
            path,
        )


class CommandServer:
    def __init__(self, injector: TouchInjector, socket_path: str, group: Optional[str]) -> None:
        self.injector = injector
        self.socket_path = socket_path
        self.group = group
        self._server: Optional[socket.socket] = None
        self._closed = False
        self._clients: set[socket.socket] = set()
        self._clients_lock = threading.Lock()

    def start(self) -> None:
        parent = os.path.dirname(self.socket_path) or "."
        os.makedirs(parent, mode=0o755, exist_ok=True)
        try:
            if os.path.exists(self.socket_path) and stat.S_ISSOCK(
                os.stat(self.socket_path).st_mode
            ):
                os.unlink(self.socket_path)
        except OSError:
            pass
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(self.socket_path)
        os.chmod(self.socket_path, 0o660)
        try:
            gid = grp.getgrnam(self.group).gr_gid if self.group else 0
        except KeyError:
            LOG.warning("group %r does not exist; socket stays root-only", self.group)
            gid = 0
        try:
            os.chown(self.socket_path, 0, gid)
        except OSError as exc:
            LOG.warning("could not chown socket: %s", exc)
        server.listen(8)
        server.settimeout(0.5)
        self._server = server
        LOG.info("listening on %s", self.socket_path)
        threading.Thread(target=self._accept_loop, name="socket-accept", daemon=True).start()
        threading.Thread(target=self._self_check_loop, name="fifo-self-check", daemon=True).start()

    def close(self) -> None:
        self._closed = True
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
        with self._clients_lock:
            for client in list(self._clients):
                try:
                    client.close()
                except OSError:
                    pass
            self._clients.clear()
        try:
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
        except OSError:
            pass

    def _self_check_loop(self) -> None:
        # If the socket exists but the FIFO has no reader, writing would fill
        # the pipe.  Android always has InputReader attached; this loop simply
        # logs a warning when the helper has not found system_server yet.
        last = None
        while not self._closed:
            status = self.injector.status()
            snapshot = (status["system_server"], status["error"])
            if snapshot != last:
                last = snapshot
                if status["system_server"] is None:
                    LOG.warning("waiting for Waydroid system_server...")
                elif status["error"]:
                    LOG.warning("input helper warning: %s", status["error"])
            time.sleep(2.0)

    def _accept_loop(self) -> None:
        while not self._closed:
            server = self._server
            if server is None:
                return
            try:
                client, _address = server.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._closed:
                    return
                continue
            with self._clients_lock:
                self._clients.add(client)
            threading.Thread(
                target=self._client_loop, args=(client,), name="socket-client", daemon=True
            ).start()

    def _client_loop(self, client: socket.socket) -> None:
        client.settimeout(2.0)
        buffer = b""
        try:
            while not self._closed:
                try:
                    chunk = client.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    text = line.decode("utf-8", "replace").strip()
                    if not text:
                        continue
                    response = self._handle(text)
                    if response is not None:
                        try:
                            client.sendall((response + "\n").encode("utf-8"))
                        except OSError:
                            break
        finally:
            # Do not release another client's touch here.  The watchdog below
            # releases a stuck finger once the controlling client disappears
            # (a crashed bot stops sending heartbeats within a few frames).
            with self._clients_lock:
                self._clients.discard(client)
            try:
                client.close()
            except OSError:
                pass

    def _handle(self, text: str) -> Optional[str]:
        parts = text.split()
        if not parts:
            return None
        command = parts[0].lower()
        try:
            if command == "ping":
                return "ok"
            if command == "status":
                return json.dumps(self.injector.status())
            if command == "down" and len(parts) >= 3:
                self.injector.down(int(parts[1]), int(parts[2]))
                return None
            if command == "move" and len(parts) >= 3:
                self.injector.move(int(parts[1]), int(parts[2]))
                return None
            if command == "up":
                self.injector.up()
                return None
            if command == "tap" and len(parts) >= 3:
                duration = int(parts[3]) if len(parts) >= 4 else 80
                self.injector.tap(int(parts[1]), int(parts[2]), duration)
                return None
        except (ValueError, IndexError) as exc:
            LOG.warning("bad command %r: %s", text, exc)
            return f"err {exc}"
        return f"err unknown command {command}"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Waydroid FIFO touch injector")
    parser.add_argument("--socket", default="/run/emoji-bot/input.sock")
    parser.add_argument("--group", default=None, help="group allowed to use the socket")
    parser.add_argument("--watchdog-ms", type=int, default=600)
    parser.add_argument("--check", action="store_true", help="print system_server status and exit")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    if args.check:
        pid = find_system_server()
        print(json.dumps({"system_server": pid}))
        return 0 if pid else 1

    injector = TouchInjector(watchdog_s=args.watchdog_ms / 1000.0)
    injector.start()
    server = CommandServer(injector, args.socket, args.group)
    server.start()

    stop = threading.Event()

    def _signal_handler(signum: int, _frame: object) -> None:
        LOG.info("received signal %s, shutting down", signum)
        stop.set()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    try:
        while not stop.wait(0.5):
            pass
    finally:
        server.close()
        injector.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
