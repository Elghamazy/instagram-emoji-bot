"""Low-latency frame capture for the Instagram emoji game.

Primary backend
---------------
``wf-recorder`` uses the wlroots screencopy protocol (native Wayland) and
writes raw BGRA frames into a FIFO at a constant 60 FPS.  There is no per-frame
process spawn and no video encoding, so the capture thread can keep the latest
frame in memory with only a few milliseconds of pipeline latency.

Fallback backend
----------------
``adb exec-out screenrecord`` streams H.264 which is decoded by ffmpeg into raw
BGR frames.  This works even if the Waydroid window is not visible, but has
higher latency.  It is a compatibility fallback, not the preferred path.
"""

from __future__ import annotations

import logging
import os
import select
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


class CaptureError(RuntimeError):
    """Raised when a capture backend cannot be started."""


@dataclass
class Frame:
    image: np.ndarray
    timestamp: float
    seq: int

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


class CaptureBase:
    """Shared latest-frame buffering and metrics."""

    name = "base"

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        self.log = logger or logging.getLogger(__name__)
        self._condition = threading.Condition()
        self._frame: Optional[Frame] = None
        self._seq = 0
        self._running = False
        self._closed = False
        self._timestamps: list[float] = []
        self._frame_count = 0
        self._last_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ public
    @property
    def running(self) -> bool:
        with self._condition:
            return self._running

    @property
    def frame_count(self) -> int:
        with self._condition:
            return self._frame_count

    @property
    def last_error(self) -> Optional[str]:
        with self._condition:
            return self._last_error

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def wait_for_frame(self, last_seq: int, timeout: float = 0.5) -> Optional[Frame]:
        """Block until a frame newer than ``last_seq`` arrives (or timeout)."""
        with self._condition:
            if self._closed:
                return None
            if self._frame is not None and self._frame.seq != last_seq:
                return self._frame
            self._condition.wait(timeout)
            if self._frame is not None and self._frame.seq != last_seq:
                return self._frame
            return None

    def latest_frame(self) -> Optional[Frame]:
        with self._condition:
            return self._frame

    def stats(self) -> dict:
        with self._condition:
            now = time.monotonic()
            fps = 0.0
            if len(self._timestamps) >= 2:
                span = self._timestamps[-1] - self._timestamps[0]
                if span > 0:
                    fps = (len(self._timestamps) - 1) / span
            age = 0.0 if self._frame is None else max(0.0, now - self._frame.timestamp)
            return {
                "backend": self.name,
                "fps": round(fps, 2),
                "frames": self._frame_count,
                "age_ms": round(age * 1000.0, 2),
                "running": self._running,
                "error": self._last_error,
            }

    # ----------------------------------------------------------------- internal
    def _publish(self, image: np.ndarray, timestamp: Optional[float] = None) -> None:
        if image is None:
            return
        now = time.monotonic() if timestamp is None else float(timestamp)
        with self._condition:
            if self._closed:
                return
            self._seq += 1
            self._frame_count += 1
            self._frame = Frame(image=image, timestamp=now, seq=self._seq)
            self._timestamps.append(now)
            if len(self._timestamps) > 180:
                del self._timestamps[: len(self._timestamps) - 180]
            self._condition.notify_all()

    def _mark_stopped(self, error: Optional[str] = None) -> None:
        with self._condition:
            self._running = False
            if error:
                self._last_error = error
            self._condition.notify_all()

    def _closed_flag(self) -> bool:
        with self._condition:
            return self._closed


class WfRecorderCapture(CaptureBase):
    """Native Wayland screencopy via a persistent wf-recorder process."""

    name = "wf-recorder"

    def __init__(
        self,
        region: dict,
        fps: int = 60,
        binary: str = "wf-recorder",
        startup_timeout: float = 6.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        super().__init__(logger)
        self.region = {
            "x": int(region["x"]),
            "y": int(region["y"]),
            "width": int(region["width"]),
            "height": int(region["height"]),
        }
        if min(self.region.values()) <= 0 and min(
            self.region["width"], self.region["height"]
        ) <= 0:
            raise CaptureError("capture region has an invalid size")
        self.fps = max(1, int(fps))
        self.binary = binary
        self.startup_timeout = float(startup_timeout)
        self._proc: Optional[subprocess.Popen] = None
        self._fd: Optional[int] = None
        self._fifo: Optional[str] = None
        self._tmpdir: Optional[str] = None
        self._stderr_tail: list[str] = []
        self._stderr_thread: Optional[threading.Thread] = None
        self._read_thread: Optional[threading.Thread] = None
        self._supervisor: Optional[threading.Thread] = None

    # -------------------------------------------------------------------- api
    def start(self) -> None:
        if shutil.which(self.binary) is None and not os.path.exists(self.binary):
            raise CaptureError(f"{self.binary!r} not found; install wf-recorder")

        self._closed = False
        self._frame = None
        self._seq = 0
        self._timestamps.clear()
        self._frame_count = 0
        self._last_error = None
        self._tmpdir = tempfile.mkdtemp(prefix="emoji-bot-capture-")
        self._fifo = os.path.join(self._tmpdir, "frames.fifo")
        os.mkfifo(self._fifo, 0o600)
        # Keep our own writer open: this prevents EOF/EAGAIN races when the
        # recorder restarts, and lets us open the read side before it starts.
        self._fd = os.open(self._fifo, os.O_RDWR | os.O_NONBLOCK)

        x, y = self.region["x"], self.region["y"]
        w, h = self.region["width"], self.region["height"]
        command = [
            self.binary,
            "-g",
            f"{x},{y} {w}x{h}",
            "-c",
            "rawvideo",
            "-x",
            "bgra",
            "-m",
            "rawvideo",
            "-r",
            str(self.fps),
            "-f",
            self._fifo,
        ]
        self.log.info("starting capture: %s", " ".join(command))
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        # wf-recorder asks before overwriting an existing file; the FIFO exists
        # by design, so answer its prompt.
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(b"y\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

        self._running = True
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop, name="wf-stderr", daemon=True
        )
        self._stderr_thread.start()
        self._read_thread = threading.Thread(
            target=self._read_loop, name="wf-reader", daemon=True
        )
        self._read_thread.start()
        self._supervisor = threading.Thread(
            target=self._supervisor_loop, name="wf-supervisor", daemon=True
        )
        self._supervisor.start()

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.latest_frame() is not None:
                self.log.info(
                    "capture ready: %dx%d at %d FPS from %s",
                    w,
                    h,
                    self.fps,
                    self.binary,
                )
                return
            if self._proc.poll() is not None:
                break
            time.sleep(0.02)

        error = self._proc.poll()
        tail = "\n".join(self._stderr_tail[-8:])
        self.stop()
        if error is not None:
            raise CaptureError(
                f"wf-recorder exited during startup (code {error}); {tail}"
            )
        raise CaptureError(f"timed out waiting for the first wf-recorder frame; {tail}")

    def stop(self) -> None:
        self._running = False
        self._closed = True
        proc = self._proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            for stream in (proc.stdin, proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
        self._proc = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._read_thread is not None:
            self._read_thread.join(timeout=1.0)
            self._read_thread = None
        self._mark_stopped()
        if self._tmpdir:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None
            self._fifo = None
        self.log.info("capture stopped")

    # ---------------------------------------------------------------- internal
    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            for raw_line in iter(proc.stderr.readline, b""):
                line = raw_line.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                self._stderr_tail.append(line)
                if len(self._stderr_tail) > 40:
                    del self._stderr_tail[: len(self._stderr_tail) - 40]
                if "error" in line.lower() or "failed" in line.lower():
                    self.log.warning("wf-recorder: %s", line)
                else:
                    self.log.debug("wf-recorder: %s", line)
        except (OSError, ValueError):
            pass

    def _read_loop(self) -> None:
        fd = self._fd
        if fd is None:
            return
        width, height = self.region["width"], self.region["height"]
        frame_bytes = width * height * 4
        buffer = bytearray()
        self.log.debug("frame assembler expects %d bytes/frame", frame_bytes)
        while not self._closed_flag():
            fd_local = self._fd
            if fd_local is None:
                break
            try:
                ready, _, _ = select.select([fd_local], [], [], 0.2)
            except (OSError, ValueError):
                break
            if not ready:
                proc = self._proc
                if proc is not None and proc.poll() is not None and not buffer:
                    break
                continue
            try:
                chunk = os.read(fd_local, 1 << 18)
            except BlockingIOError:
                continue
            except OSError as exc:
                if self._closed_flag():
                    break
                self.log.error("capture read error: %s", exc)
                break
            if not chunk:
                continue
            buffer.extend(chunk)
            while len(buffer) >= frame_bytes:
                raw = bytes(buffer[:frame_bytes])
                del buffer[:frame_bytes]
                self._handle_raw(raw, width, height)

        if not self._closed_flag():
            self._mark_stopped("wf-recorder stream ended")

    def _handle_raw(self, raw: bytes, width: int, height: int) -> None:
        try:
            bgra = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
            bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        except (ValueError, cv2.error) as exc:
            self.log.error("bad raw frame: %s", exc)
            return
        self._publish(bgr, time.monotonic())

    def _supervisor_loop(self) -> None:
        while not self._closed_flag():
            proc = self._proc
            if proc is None:
                return
            code = proc.poll()
            if code is not None:
                tail = " | ".join(self._stderr_tail[-3:])
                self.log.warning("wf-recorder exited with code %s %s", code, tail)
                self._mark_stopped(f"wf-recorder exited with code {code}")
                return
            time.sleep(0.25)


class AdbScreenrecordCapture(CaptureBase):
    """Fallback capture: adb screenrecord H.264 decoded by ffmpeg."""

    name = "adb-screenrecord"

    def __init__(
        self,
        serial: str,
        width: int,
        height: int,
        adb: str = "adb",
        ffmpeg: str = "ffmpeg",
        startup_timeout: float = 8.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        super().__init__(logger)
        self.serial = serial
        self.width = int(width)
        self.height = int(height)
        self.adb = adb
        self.ffmpeg = ffmpeg
        self.startup_timeout = float(startup_timeout)
        self._adb: Optional[subprocess.Popen] = None
        self._ffmpeg: Optional[subprocess.Popen] = None
        self._read_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._stderr_tail: list[str] = []
        self._restart_count = 0

    def start(self) -> None:
        if shutil.which(self.adb) is None:
            raise CaptureError("adb not found")
        if shutil.which(self.ffmpeg) is None:
            raise CaptureError("ffmpeg not found")

        self._closed = False
        self._frame = None
        self._seq = 0
        self._timestamps.clear()
        self._frame_count = 0
        self._last_error = None
        self._restart_count = 0

        adb_command = [
            self.adb,
            "-s",
            self.serial,
            "exec-out",
            "screenrecord",
            "--time-limit",
            "180",
            "--size",
            f"{self.width}x{self.height}",
            "--bit-rate",
            "16000000",
            "--output-format=h264",
            "-",
        ]
        ffmpeg_command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-probesize",
            "32",
            "-flags",
            "low_delay",
            "-threads",
            "1",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-an",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        self.log.info("starting ADB capture: %s", " ".join(adb_command))
        self._adb = subprocess.Popen(
            adb_command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        assert self._adb.stdout is not None
        self._ffmpeg = subprocess.Popen(
            ffmpeg_command,
            stdin=self._adb.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        # The child owns the adb stdout descriptor now.
        self._adb.stdout.close()
        self._running = True
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop, name="adb-stderr", daemon=True
        )
        self._stderr_thread.start()
        self._read_thread = threading.Thread(
            target=self._read_loop, name="adb-reader", daemon=True
        )
        self._read_thread.start()

        deadline = time.monotonic() + self.startup_timeout
        snapshot_at = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            if not self.running:
                break
            if self.latest_frame() is not None:
                self.log.info(
                    "ADB capture ready: %dx%d (fallback backend)", self.width, self.height
                )
                return
            if time.monotonic() >= snapshot_at:
                # screenrecord may emit only one H.264 access unit on an idle
                # screen. FFmpeg needs more input before it can yield a frame.
                # Seed the buffer once; the stream takes over on movement.
                self._seed_idle_frame()
                snapshot_at = float("inf")
            time.sleep(0.02)
        tail = "\n".join(self._stderr_tail[-8:])
        self.stop()
        raise CaptureError(f"ADB capture did not produce frames; {tail}")

    def _seed_idle_frame(self) -> None:
        try:
            result = subprocess.run(
                [self.adb, "-s", self.serial, "exec-out", "screencap", "-p"],
                capture_output=True,
                check=True,
                timeout=2.0,
            )
            image = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, subprocess.SubprocessError, cv2.error) as exc:
            self.log.debug("could not seed idle ADB frame: %s", exc)
            return
        with self._condition:
            if self._frame is None and self._running:
                self._publish(image)

    def stop(self) -> None:
        self._running = False
        self._closed = True
        for proc in (self._ffmpeg, self._adb):
            if proc is None:
                continue
            try:
                if proc.poll() is None:
                    proc.terminate()
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
        self._adb = None
        self._ffmpeg = None
        if self._read_thread is not None:
            self._read_thread.join(timeout=1.0)
            self._read_thread = None
        self._mark_stopped()
        self.log.info("ADB capture stopped")

    def _stderr_loop(self) -> None:
        adb = self._adb
        if adb is not None and adb.stderr is not None:
            try:
                for raw_line in iter(adb.stderr.readline, b""):
                    line = raw_line.decode("utf-8", "replace").rstrip()
                    if line:
                        self._stderr_tail.append("adb: " + line)
            except (OSError, ValueError):
                pass
        ffmpeg = self._ffmpeg
        if ffmpeg is not None and ffmpeg.stderr is not None:
            try:
                for raw_line in iter(ffmpeg.stderr.readline, b""):
                    line = raw_line.decode("utf-8", "replace").rstrip()
                    if line:
                        self._stderr_tail.append("ffmpeg: " + line)
            except (OSError, ValueError):
                pass

    def _read_loop(self) -> None:
        ffmpeg = self._ffmpeg
        if ffmpeg is None or ffmpeg.stdout is None:
            return
        frame_bytes = self.width * self.height * 3
        buffer = bytearray()
        while not self._closed_flag():
            f = self._ffmpeg
            if f is None or f.stdout is None:
                break
            try:
                chunk = f.stdout.read(1 << 18)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            buffer.extend(chunk)
            while len(buffer) >= frame_bytes:
                raw = bytes(buffer[:frame_bytes])
                del buffer[:frame_bytes]
                try:
                    image = np.frombuffer(raw, dtype=np.uint8).reshape(
                        self.height, self.width, 3
                    )
                except ValueError as exc:
                    self.log.error("ADB frame size mismatch: %s", exc)
                    break
                self._publish(image.copy(), time.monotonic())
        if not self._closed_flag():
            self._mark_stopped("ADB stream ended")

def create_capture(
    config: dict,
    region: Optional[dict],
    logger: Optional[logging.Logger] = None,
) -> CaptureBase:
    """Instantiate the configured capture backend, with automatic fallback."""
    log = logger or logging.getLogger(__name__)
    capture_cfg = config["capture"]
    backend = str(capture_cfg.get("backend", "auto")).lower()
    errors: list[str] = []

    if backend in ("auto", "wf-recorder", "wf"):
        if region is None:
            errors.append("no wf-recorder region available (window not found)")
        else:
            try:
                return WfRecorderCapture(
                    region=region,
                    fps=int(capture_cfg.get("fps", 60)),
                    binary=str(capture_cfg.get("wf_recorder", "wf-recorder")),
                    startup_timeout=float(capture_cfg.get("startup_timeout_s", 6.0)),
                    logger=log,
                )
            except Exception as exc:  # noqa: BLE001 - fallback path
                log.warning("wf-recorder capture unavailable: %s", exc)
                errors.append(str(exc))
                if backend != "auto":
                    raise

    if backend in ("auto", "adb", "screenrecord"):
        try:
            return AdbScreenrecordCapture(
                serial=str(capture_cfg.get("adb_serial", "192.168.240.112:5555")),
                width=int(config["game"]["logical_width"]),
                height=int(config["game"]["logical_height"]),
                startup_timeout=float(capture_cfg.get("startup_timeout_s", 6.0)) + 2.0,
                logger=log,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("ADB capture unavailable: %s", exc)
            errors.append(str(exc))

    raise CaptureError("no capture backend available: " + "; ".join(errors))
