"""Low-latency paddle control.

The controller turns a predicted intercept into touch coordinates and pushes
them through one of three backends:

* ``helper`` (preferred) - a persistent connection to the privileged helper,
  which writes Linux input events straight into Waydroid's touch FIFO.
* ``uinput`` (fallback) - a virtual absolute touchscreen created with evdev.
  It works without root but only while the Waydroid window has focus and is
  visible on screen.
* ``null`` - no injection at all, used for observation-only runs and tests.

The controller keeps the finger down for the whole round (the game's paddle is
only shown while touching), aims at the predicted impact point, freezes the
target just before impact, and releases immediately whenever the round ends.
Every backend call is fire-and-forget except for a small heartbeat, so a 60 FPS
control loop costs well under a millisecond per frame.
"""

from __future__ import annotations

import grp
import logging
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Optional, Protocol

from physics import BallPredictor, Intercept, PlayfieldGeometry
from vision import Detection, GameState


class BackendError(RuntimeError):
    """The input backend is not available."""


class InputBackend(Protocol):
    name: str

    def connect(self) -> None: ...

    def down(self, x: int, y: int) -> None: ...

    def move(self, x: int, y: int) -> None: ...

    def up(self) -> None: ...

    def close(self) -> None: ...


# --------------------------------------------------------------------------- #
# helper backend
# --------------------------------------------------------------------------- #
class HelperBackend:
    """Persistent client for :mod:`input_helper`'s Unix socket."""

    name = "helper"

    def __init__(
        self,
        socket_path: str,
        helper_script: str,
        auto_start: bool = True,
        watchdog_ms: int = 600,
        connect_timeout: float = 0.6,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.socket_path = socket_path
        self.helper_script = helper_script
        self.auto_start = bool(auto_start)
        self.watchdog_ms = int(watchdog_ms)
        self.connect_timeout = float(connect_timeout)
        self.log = logger or logging.getLogger(__name__)
        self._sock: Optional[socket.socket] = None
        self._last_attempt = 0.0
        self._starting = False

    # ---------------------------------------------------------------- protocol
    def connect(self) -> None:
        if self._sock is not None:
            return
        if self._try_connect():
            return
        if not self.auto_start:
            raise BackendError(f"input helper is not running at {self.socket_path}")
        self._start_helper()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if self._try_connect():
                return
            time.sleep(0.08)
        raise BackendError(
            f"input helper did not come up at {self.socket_path}; "
            "run setup.sh or start emoji-bot-input.service"
        )

    def _try_connect(self) -> bool:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.connect_timeout)
        try:
            sock.connect(self.socket_path)
            sock.sendall(b"ping\n")
            sock.settimeout(1.0)
            reply = sock.recv(64)
            if reply.strip() != b"ok":
                raise OSError(f"unexpected helper reply {reply!r}")
            sock.settimeout(None)
        except (OSError, ValueError):
            try:
                sock.close()
            except OSError:
                pass
            return False
        self._sock = sock
        self.log.info("connected to input helper at %s", self.socket_path)
        return True

    def _start_helper(self) -> None:
        now = time.monotonic()
        if self._starting or now - self._last_attempt < 2.0:
            return
        self._last_attempt = now
        self._starting = True
        try:
            if os.path.exists("/etc/systemd/system/emoji-bot-input.service"):
                result = self._run(
                    ["sudo", "-n", "systemctl", "start", "emoji-bot-input.service"]
                )
                if result == 0:
                    self.log.info("started emoji-bot-input.service")
                    return
                self.log.warning("could not start emoji-bot-input.service via sudo")
            script = os.path.abspath(self.helper_script)
            if not os.path.exists(script):
                raise BackendError(f"helper script not found: {script}")
            group = _primary_group()
            log_path = os.path.join(tempfile.gettempdir(), "emoji-bot-input.log")
            log_file = open(log_path, "ab", buffering=0)  # noqa: SIM115
            command = [
                "sudo",
                "-n",
                sys.executable,
                script,
                "--socket",
                self.socket_path,
                "--group",
                group,
                "--watchdog-ms",
                str(self.watchdog_ms),
            ]
            self.log.info("starting input helper: %s", " ".join(command))
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                start_new_session=True,
                close_fds=True,
            )
        except (OSError, BackendError) as exc:
            self.log.error("could not start input helper: %s", exc)
        finally:
            self._starting = False

    @staticmethod
    def _run(command: list[str]) -> int:
        try:
            return subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8.0,
                check=False,
            ).returncode
        except (OSError, subprocess.TimeoutExpired):
            return 1

    def _send(self, text: str) -> None:
        if self._sock is None:
            now = time.monotonic()
            if now - self._last_attempt < 0.5:
                return
            self._last_attempt = now
            if not self._try_connect():
                return
        assert self._sock is not None
        try:
            self._sock.sendall(text.encode("ascii"))
        except (OSError, ValueError) as exc:
            self.log.warning("input helper connection lost: %s", exc)
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    # ---------------------------------------------------------------- commands
    def down(self, x: int, y: int) -> None:
        self._send(f"down {int(x)} {int(y)}\n")

    def move(self, x: int, y: int) -> None:
        self._send(f"move {int(x)} {int(y)}\n")

    def up(self) -> None:
        self._send("up\n")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.sendall(b"up\n")
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def _primary_group() -> str:
    try:
        return grp.getgrgid(os.getgid()).gr_name
    except KeyError:
        return os.environ.get("USER", "root")


# --------------------------------------------------------------------------- #
# uinput fallback
# --------------------------------------------------------------------------- #
class UinputBackend:
    """Virtual absolute touchscreen over the whole host screen.

    This fallback needs access to ``/dev/uinput``.  It injects on the host
    compositor level, so it only reaches Waydroid while its window has focus.
    """

    name = "uinput"

    def __init__(
        self,
        device_name: str,
        screen_width: int,
        screen_height: int,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.device_name = device_name
        self.screen_width = int(screen_width)
        self.screen_height = int(screen_height)
        self.log = logger or logging.getLogger(__name__)
        self._device = None
        self._down = False
        self._x = 0
        self._y = 0

    def connect(self) -> None:
        try:
            from evdev import AbsInfo, UInput, ecodes as e
        except ImportError as exc:
            raise BackendError("python-evdev is not installed") from exc

        def axis(maximum: int) -> "AbsInfo":
            return AbsInfo(0, 0, maximum, 0, 0, 0)

        caps = {
            e.EV_KEY: [e.BTN_TOUCH],
            e.EV_ABS: [
                (e.ABS_X, axis(self.screen_width - 1)),
                (e.ABS_Y, axis(self.screen_height - 1)),
                (e.ABS_MT_SLOT, axis(9)),
                (e.ABS_MT_TRACKING_ID, axis(65535)),
                (e.ABS_MT_POSITION_X, axis(self.screen_width - 1)),
                (e.ABS_MT_POSITION_Y, axis(self.screen_height - 1)),
                (e.ABS_MT_PRESSURE, axis(255)),
                (e.ABS_MT_TOUCH_MAJOR, axis(255)),
            ],
        }
        try:
            self._device = UInput(
                caps, name=self.device_name, input_props=[e.INPUT_PROP_DIRECT]
            )
        except (OSError, PermissionError) as exc:
            raise BackendError(f"cannot create uinput device: {exc}") from exc
        time.sleep(0.25)
        self.log.info("created uinput touchscreen %r", self.device_name)

    def _emit(self, events: list[tuple[int, int, int]]) -> None:
        if self._device is None:
            return
        try:
            for kind, code, value in events:
                self._device.write(kind, code, value)
            self._device.syn()
        except OSError as exc:
            self.log.warning("uinput write failed: %s", exc)

    def down(self, x: int, y: int) -> None:
        from evdev import ecodes as e

        self._x = max(0, min(self.screen_width - 1, int(x)))
        self._y = max(0, min(self.screen_height - 1, int(y)))
        self._emit(
            [
                (e.EV_ABS, e.ABS_MT_SLOT, 0),
                (e.EV_ABS, e.ABS_MT_TRACKING_ID, 7),
                (e.EV_ABS, e.ABS_MT_POSITION_X, self._x),
                (e.EV_ABS, e.ABS_MT_POSITION_Y, self._y),
                (e.EV_ABS, e.ABS_X, self._x),
                (e.EV_ABS, e.ABS_Y, self._y),
                (e.EV_ABS, e.ABS_MT_PRESSURE, 128),
                (e.EV_ABS, e.ABS_MT_TOUCH_MAJOR, 8),
                (e.EV_KEY, e.BTN_TOUCH, 1),
            ]
        )
        self._down = True

    def move(self, x: int, y: int) -> None:
        from evdev import ecodes as e

        self._x = max(0, min(self.screen_width - 1, int(x)))
        self._y = max(0, min(self.screen_height - 1, int(y)))
        if not self._down:
            return
        self._emit(
            [
                (e.EV_ABS, e.ABS_MT_SLOT, 0),
                (e.EV_ABS, e.ABS_MT_POSITION_X, self._x),
                (e.EV_ABS, e.ABS_MT_POSITION_Y, self._y),
                (e.EV_ABS, e.ABS_X, self._x),
                (e.EV_ABS, e.ABS_Y, self._y),
            ]
        )

    def up(self) -> None:
        from evdev import ecodes as e

        if not self._down:
            return
        self._emit(
            [
                (e.EV_ABS, e.ABS_MT_TRACKING_ID, -1),
                (e.EV_KEY, e.BTN_TOUCH, 0),
            ]
        )
        self._down = False

    def close(self) -> None:
        try:
            self.up()
        finally:
            if self._device is not None:
                try:
                    self._device.close()
                except OSError:
                    pass
                self._device = None


class NullBackend:
    name = "null"

    def connect(self) -> None:
        pass

    def down(self, x: int, y: int) -> None:
        pass

    def move(self, x: int, y: int) -> None:
        pass

    def up(self) -> None:
        pass

    def close(self) -> None:
        pass


def create_backend(
    config: dict,
    touch: dict,
    window: Optional[dict],
    logger: Optional[logging.Logger] = None,
    force: Optional[str] = None,
) -> InputBackend:
    """Build the configured backend, falling back from helper to uinput."""
    log = logger or logging.getLogger(__name__)
    input_cfg = config["input"]
    choice = (force or str(input_cfg.get("backend", "auto"))).lower()
    if choice in ("null", "none", "off"):
        return NullBackend()

    errors: list[str] = []
    if choice in ("auto", "helper", "fifo"):
        try:
            backend = HelperBackend(
                socket_path=str(input_cfg.get("fifo_socket", "/run/emoji-bot/input.sock")),
                helper_script=str(
                    input_cfg.get(
                        "helper_script",
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_helper.py"),
                    )
                ),
                auto_start=bool(input_cfg.get("auto_start_helper", True)),
                watchdog_ms=int(input_cfg.get("watchdog_ms", 600)),
                logger=log,
            )
            backend.connect()
            return backend
        except BackendError as exc:
            errors.append(f"helper: {exc}")
            log.warning("helper input unavailable: %s", exc)
            if choice != "auto":
                raise

    if choice in ("auto", "uinput"):
        if window is None:
            errors.append("uinput: window position unknown")
        else:
            uinput_cfg = input_cfg.get("uinput", {})
            try:
                backend = UinputBackend(
                    device_name=str(uinput_cfg.get("device_name", "emoji-bot-touch")),
                    screen_width=int(uinput_cfg.get("screen_width", 1366)),
                    screen_height=int(uinput_cfg.get("screen_height", 768)),
                    logger=log,
                )
                backend.connect()
                log.warning(
                    "using uinput fallback; Waydroid must stay focused and visible"
                )
                return backend
            except BackendError as exc:
                errors.append(f"uinput: {exc}")
                log.warning("uinput input unavailable: %s", exc)
                if choice != "auto":
                    raise

    if choice != "auto":
        raise BackendError("; ".join(errors) or f"unknown input backend {choice!r}")
    log.error(
        "no input backend available (%s); starting in observation-only mode",
        "; ".join(errors),
    )
    return NullBackend()


# --------------------------------------------------------------------------- #
# controller
# --------------------------------------------------------------------------- #
@dataclass
class ControlStatus:
    backend: str
    armed: bool
    down: bool
    target: Optional[float]
    raw: Optional[tuple[int, int]]
    sends: int
    last_send_age_ms: float


class PaddleController:
    def __init__(
        self,
        config: dict,
        touch: dict,
        window: Optional[dict],
        backend: Optional[InputBackend] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config
        self.log = logger or logging.getLogger(__name__)
        self.geometry = PlayfieldGeometry.from_config(config)
        self.window = window or {"x": 0, "y": 0}
        self.touch = {
            "offset_x": float(touch.get("offset_x", 140.0)),
            "offset_y": float(touch.get("offset_y", 0.0)),
            "scale_x": float(touch.get("scale_x", 384.0 / 718.0)),
            "scale_y": float(touch.get("scale_y", 718.0 / 1342.0)),
        }
        self.hold_y = float(config["input"].get("hold_logical_y", 1180.0))
        self.tap_ms = int(config["input"].get("tap_ms", 80))
        self.aim_horizon = float(config["control"].get("aim_horizon_s", 1.35))
        self.heartbeat = float(config["control"].get("heartbeat_ms", 250)) / 1000.0
        self.deadband = float(config["physics"].get("target_deadband_px", 4.0))
        self.commit = float(config["physics"].get("commit_window_ms", 90.0)) / 1000.0
        self.paddle_width = float(config["game"]["paddle"]["width"])
        self.backend = backend or create_backend(config, self.touch, window, self.log)
        self.log.info("input backend: %s", self.backend.name)

        self._armed = False
        self._down = False
        self._target: Optional[float] = None
        self._raw: Optional[tuple[int, int]] = None
        self._last_target: Optional[float] = None
        self._last_send = 0.0
        self._sends = 0
        self._session = 0

    # ---------------------------------------------------------------- mapping
    def logical_to_raw(self, x: float, y: float) -> tuple[int, int]:
        raw_x = self.touch["offset_x"] + float(x) * self.touch["scale_x"]
        raw_y = self.touch["offset_y"] + float(y) * self.touch["scale_y"]
        if isinstance(self.backend, UinputBackend):
            raw_x += float(self.window.get("x", 0))
            raw_y += float(self.window.get("y", 0))
        return int(round(raw_x)), int(round(raw_y))

    def set_touch(self, touch: dict, window: Optional[dict] = None) -> None:
        self.touch.update(
            {
                "offset_x": float(touch["offset_x"]),
                "offset_y": float(touch["offset_y"]),
                "scale_x": float(touch["scale_x"]),
                "scale_y": float(touch["scale_y"]),
            }
        )
        if window is not None:
            self.window = window

    # ------------------------------------------------------------------- state
    @property
    def armed(self) -> bool:
        return self._armed

    def arm(self) -> None:
        if not self._armed:
            self.log.info("armed: paddle control enabled")
        self._armed = True

    def disarm(self) -> None:
        if self._armed:
            self.log.info("disarmed: observation only")
        self._armed = False
        self.release()

    def release(self) -> None:
        if self._down:
            self.backend.up()
            self._down = False
        self._target = None
        self._last_target = None
        self._raw = None

    def emergency_stop(self) -> None:
        self.log.warning("EMERGENCY STOP: releasing touch and disarming")
        self._armed = False
        self.release()

    def close(self) -> None:
        try:
            self.release()
        finally:
            self.backend.close()

    # ------------------------------------------------------------------ control
    def update(
        self,
        detection: Detection,
        predictor: BallPredictor,
        now: Optional[float] = None,
    ) -> None:
        now = time.monotonic() if now is None else float(now)
        if not self._armed or detection.state != GameState.PLAYING:
            self.release()
            return

        target = self._choose_target(detection, predictor)
        if target is None:
            # Hold the current position (or put a finger down at the paddle /
            # centre if the round just started and nothing is down yet).
            if not self._down:
                fallback = (
                    detection.paddle_x
                    if detection.paddle_x is not None
                    else (self.geometry.left + self.geometry.right) / 2.0
                )
                self._place(fallback, now)
            elif now - self._last_send >= self.heartbeat:
                self._heartbeat(now)
            return

        target = self.geometry.clamp_paddle(float(target))
        self._target = target
        if not self._down:
            self._place(target, now)
            return
        assert self._raw is not None
        if (
            detection.paddle_x is not None
            and self._last_target is not None
            and abs(target - self._last_target) < self.deadband
            and abs(detection.paddle_x - self._last_target) > self.paddle_width / 3
            and now - self._last_send >= 2.0 / 60.0
        ):
            # Some moves arrive several frames late. Reassert a settled aim
            # while the visible paddle is still elsewhere instead of waiting
            # the full watchdog heartbeat interval.
            self._heartbeat(now)
            return
        if (
            self._last_target is None
            or abs(target - self._last_target) >= self.deadband
            or now - self._last_send >= self.heartbeat
        ):
            raw_x, raw_y = self.logical_to_raw(target, self.hold_y)
            if (raw_x, raw_y) != self._raw or now - self._last_send >= self.heartbeat:
                self.backend.move(raw_x, raw_y)
                self._raw = (raw_x, raw_y)
                self._last_target = target
                self._last_send = now
                self._sends += 1

    def _choose_target(
        self, detection: Detection, predictor: BallPredictor
    ) -> Optional[float]:
        if not predictor.ready:
            # Bootstrap: while the predictor has no velocity yet, at least stay
            # under a descending ball.  Vision gate keeps this from chasing
            # decorative hearts during the game-over burst.
            if (
                detection.ball is not None
                and predictor.vy > 0.0
                and detection.ball[1] > self.geometry.top
            ):
                return detection.ball[0]
            return None

        intercept: Optional[Intercept] = predictor.intercept()
        if intercept is None:
            return None
        if intercept.t > self.aim_horizon:
            return None
        target = self.geometry.clamp_paddle(intercept.x)
        if self._last_target is None or intercept.t > self.commit:
            return target

        # The game takes four to six 60 Hz frames to show a moved paddle.
        # At high ball speed, use the early end of that window for substantial
        # corrections only; leave the paddle still when it already covers x.
        fast = min(1.0, max(0.0, (intercept.speed - 2500.0) / 2500.0))
        correction_window = min(self.commit, 4.0 / 60.0)
        earliest = self.commit - fast * (self.commit - correction_window)
        if intercept.t > earliest and abs(target - self._last_target) > self.paddle_width / 3:
            return target
        return self._last_target

    def _place(self, logical_x: float, now: float) -> None:
        self._session += 1
        raw_x, raw_y = self.logical_to_raw(logical_x, self.hold_y)
        self.backend.down(raw_x, raw_y)
        self._down = True
        self._raw = (raw_x, raw_y)
        self._target = logical_x
        self._last_target = logical_x
        self._last_send = now
        self._sends += 1

    def _heartbeat(self, now: float) -> None:
        if self._raw is None:
            return
        self.backend.move(self._raw[0], self._raw[1])
        self._last_send = now
        self._sends += 1

    # ------------------------------------------------------- calibration helpers
    def hold_raw(self, raw_x: int, raw_y: int) -> None:
        """Hold the touch at backend coordinates (used by touch calibration)."""
        if self._down:
            self.backend.move(int(raw_x), int(raw_y))
        else:
            self.backend.down(int(raw_x), int(raw_y))
        self._down = True
        self._raw = (int(raw_x), int(raw_y))
        self._last_send = time.monotonic()

    # --------------------------------------------------------------------- tap
    def tap_logical(self, x: float, y: float) -> None:
        """Tap at a logical game coordinate (used for Play again)."""
        raw_x, raw_y = self.logical_to_raw(x, y)
        self.backend.down(raw_x, raw_y)
        try:
            time.sleep(self.tap_ms / 1000.0)
        finally:
            self.backend.up()
            self._down = False
            self._raw = None

    # ------------------------------------------------------------------ status
    def status(self, now: Optional[float] = None) -> ControlStatus:
        now = time.monotonic() if now is None else now
        return ControlStatus(
            backend=self.backend.name,
            armed=self._armed,
            down=self._down,
            target=self._target,
            raw=self._raw,
            sends=self._sends,
            last_send_age_ms=(
                float("inf") if self._last_send == 0.0 else (now - self._last_send) * 1000.0
            ),
        )


def intercept_staleness(predictor: BallPredictor, now: float) -> float:
    """Small helper used by the debug overlay."""
    age = predictor.staleness(now)
    if math.isinf(age):
        return 999.0
    return age
