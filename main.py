#!/usr/bin/env python3
"""Instagram emoji bouncing game bot.

Run ``python main.py`` (or ``./.venv/bin/python main.py``) to start in
observation-only mode.  Press F8 to arm paddle control, F9 for the preview,
F10 to recalibrate, F11 to toggle auto-restart and F12 for an emergency stop.

Design priorities, in order: never lose a touch, never leave a finger stuck,
keep the capture pipeline at 60 FPS, and keep control latency at one frame.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

from calibration import (
    apply_saved_calibration,
    apply_touch_mapping,
    find_window,
    load_calibration,
    resolve_geometry,
    save_calibration,
    update_from_detection,
)
from capture import CaptureBase, CaptureError, create_capture
from controller import (
    BackendError,
    NullBackend,
    PaddleController,
    UinputBackend,
    create_backend,
)
from debug import DebugView, annotate
from hotkeys import Hotkeys
from physics import BallPredictor, PlayfieldGeometry
from vision import Detection, GameState, GameVision, VisionConfig

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_DIR / "config.json"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    for section in ("capture", "game", "physics", "input", "control", "debug"):
        if section not in config:
            raise SystemExit(f"config is missing the {section!r} section")
    return config


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play Instagram's emoji bouncing game in Waydroid",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--arm", action="store_true", help="start with control armed")
    parser.add_argument(
        "--observe", action="store_true", help="force observation-only startup"
    )
    parser.add_argument(
        "--debug", dest="debug", action="store_true", default=None, help="start preview"
    )
    parser.add_argument(
        "--no-debug", dest="debug", action="store_false", help="disable the preview"
    )
    parser.add_argument(
        "--no-hotkeys", action="store_true", help="do not register Hyprland bindings"
    )
    parser.add_argument(
        "--capture-backend",
        choices=("auto", "wf-recorder", "adb"),
        default=None,
        help="override the capture backend",
    )
    parser.add_argument(
        "--input-backend",
        choices=("auto", "helper", "uinput", "null"),
        default=None,
        help="override the input backend",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="manual capture region as X,Y WxH (host pixels), disables auto-detection",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="stop automatically after this many seconds (0 = run until stopped)",
    )
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    parser.add_argument("--quiet", action="store_true", help="warnings only")
    parser.add_argument("--version", action="version", version="emoji-bot 1.0")
    return parser.parse_args(argv)


def configure_logging(args: argparse.Namespace) -> None:
    level = logging.INFO
    if args.verbose:
        level = logging.DEBUG
    elif args.quiet:
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)


def parse_region(text: str) -> dict:
    try:
        position, size = text.strip().split()
        x, y = [int(value) for value in position.split(",")]
        width, height = [int(value) for value in size.lower().split("x")]
    except (ValueError, AttributeError) as exc:
        raise SystemExit(f"bad --region {text!r}; expected 'X,Y WxH'") from exc
    if width <= 0 or height <= 0 or x < 0 or y < 0:
        raise SystemExit("bad --region: coordinates and size must be positive")
    return {"x": x, "y": y, "width": width, "height": height}


class EmojiBot:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.config = load_config(args.config)
        self.log = logging.getLogger("emoji-bot")

        if args.region:
            self.config["capture"]["auto_region"] = False
            self.config["capture"]["region"] = parse_region(args.region)
        if args.capture_backend:
            self.config["capture"]["backend"] = args.capture_backend
        if args.input_backend:
            self.config["input"]["backend"] = args.input_backend

        self.vision = GameVision(VisionConfig(
            logical_width=int(self.config["game"]["logical_width"]),
            logical_height=int(self.config["game"]["logical_height"]),
            ball_radius=float(self.config["game"]["ball"]["radius"]),
            paddle_width=float(self.config["game"]["paddle"]["width"]),
            paddle_height=float(self.config["game"]["paddle"]["height"]),
        ))
        self.geometry: dict = {}
        self.window: Optional[dict] = None
        self.capture: Optional[CaptureBase] = None
        self.controller: Optional[PaddleController] = None
        self.predictor: Optional[BallPredictor] = None
        self.debug: Optional[DebugView] = None
        self.hotkeys: Optional[Hotkeys] = None

        self.auto_restart = bool(self.config["control"].get("auto_restart", False))
        self.armed = False
        self.stop_requested = False
        self.signal_toggle = False
        self.last_seq = 0
        self.last_detection: Optional[Detection] = None
        self.last_ball: Optional[tuple[float, float]] = None
        self.last_ball_t = 0.0
        self.game_over_since: Optional[float] = None
        self.next_restart = 0.0
        self.restart_attempts = 0
        self.started_at = time.monotonic()
        self.deadline = (
            self.started_at + args.duration if args.duration > 0 else float("inf")
        )
        self._next_capture_retry = 0.0
        self._next_stats = self.started_at + 5.0
        self._processed_frames = 0
        self._last_processed_at = self.started_at
        self._loop_fps = 0.0

    # ------------------------------------------------------------------ startup
    def start(self) -> None:
        self.log.info("project: %s", PROJECT_DIR)
        self._prepare_geometry()
        self.capture = self._open_capture()
        assert self.capture is not None

        saved = load_calibration()
        if saved:
            apply_saved_calibration(self.config, saved)
            self.vision.config.ball_radius = float(self.config["game"]["ball"]["radius"])
        self.predictor = self._new_predictor()

        touch = self.geometry["touch"]
        apply_touch_mapping(self.config, touch)
        try:
            backend = create_backend(
                self.config,
                touch,
                self.window,
                self.log,
                force=self.args.input_backend,
            )
        except BackendError as exc:
            self.log.error("could not create input backend: %s", exc)
            self.log.error("continuing in observation-only mode")
            backend = create_backend(self.config, touch, self.window, self.log, force="null")

        self.controller = PaddleController(
            self.config, touch, self.window, backend=backend, logger=self.log
        )

        start_armed = bool(self.config["control"].get("start_armed", False))
        if self.args.arm:
            start_armed = True
        if self.args.observe:
            start_armed = False
        if start_armed:
            if isinstance(self.controller.backend, NullBackend):
                self.log.error("no input backend: cannot start armed; observing")
            else:
                self.armed = True
                self.controller.arm()

        if not self.args.no_hotkeys:
            self.hotkeys = Hotkeys(self.log)
            if not self.hotkeys.start():
                self.log.warning("hotkeys unavailable; use Ctrl+C to stop")
        else:
            self.log.info("hotkeys disabled by --no-hotkeys")

        want_debug = (
            self.args.debug
            if self.args.debug is not None
            else bool(self.config["debug"].get("start_enabled", False))
        )
        if want_debug:
            self._start_debug()

        self.log.info(
            "ready: region=%s touch=%s backend=%s armed=%s auto_restart=%s",
            self.geometry.get("region"),
            self.geometry.get("touch"),
            self.controller.backend.name,
            self.armed,
            self.auto_restart,
        )
        if not self.armed:
            self.log.info("observation mode: press F8 to arm")

    def _prepare_geometry(self) -> None:
        geometry = resolve_geometry(self.config, self.log)
        window = geometry.get("window")
        if window is None:
            window = find_window(str(self.config["capture"].get("window_class", "Waydroid")))
        self.window = window
        if window is not None:
            geometry["window"] = window
        self.geometry = geometry
        self.log.info(
            "capture region: %s (source=%s)", geometry.get("region"), geometry.get("source")
        )

    def _open_capture(self) -> CaptureBase:
        backend = str(self.config["capture"].get("backend", "auto")).lower()
        if backend in ("wf", "wf-recorder"):
            choices = ["wf-recorder"]
        elif backend in ("adb", "screenrecord"):
            choices = ["adb"]
        else:
            choices = ["wf-recorder", "adb"]

        errors: list[str] = []
        for choice in choices:
            attempt_config = copy.deepcopy(self.config)
            attempt_config["capture"]["backend"] = choice
            instance: Optional[CaptureBase] = None
            try:
                instance = create_capture(
                    attempt_config, self.geometry.get("region"), self.log
                )
                instance.start()
                self.log.info("capture backend ready: %s", instance.name)
                return instance
            except (CaptureError, OSError, ValueError) as exc:
                errors.append(f"{choice}: {exc}")
                self.log.warning("%s capture failed: %s", choice, exc)
                if instance is not None:
                    try:
                        instance.stop()
                    except Exception:  # noqa: BLE001 - best effort cleanup
                        pass
        raise CaptureError("no capture backend started: " + "; ".join(errors))

    def _new_predictor(self) -> BallPredictor:
        native_capture = self.capture is not None and self.capture.name == "wf-recorder"
        return BallPredictor(
            PlayfieldGeometry.from_config(self.config),
            velocity_window=int(self.config["physics"].get("velocity_window", 7)),
            min_speed_px_s=float(self.config["physics"].get("min_speed_px_s", 100.0)),
            game_tick_hz=60.0 if native_capture else None,
        )

    def _start_debug(self) -> None:
        if self.debug is not None and self.debug.active:
            return
        debug_cfg = self.config["debug"]
        video_w, video_h = self._debug_video_size()
        display = debug_cfg.get("video_size", [384, 718])
        display_w = int(display[0])
        display_h = int(display[1])
        self.debug = DebugView(
            video_width=video_w,
            video_height=video_h,
            display_width=display_w,
            display_height=display_h,
            fps=int(debug_cfg.get("fps", 30)),
            window_x=int(debug_cfg.get("window_x", 12)),
            window_y=int(debug_cfg.get("window_y", 38)),
            title=str(debug_cfg.get("window_title", "Emoji Bot Debug")),
            logger=self.log,
        )
        self.debug.start()

    def _debug_video_size(self) -> tuple[int, int]:
        if self.capture is not None and self.capture.latest_frame() is not None:
            frame = self.capture.latest_frame()
            assert frame is not None
            return frame.width, frame.height
        if self.capture is not None and self.capture.name == "adb-screenrecord":
            return (
                int(self.config["game"]["logical_width"]),
                int(self.config["game"]["logical_height"]),
            )
        region = self.geometry.get("region")
        if region:
            return int(region["width"]), int(region["height"])
        return (
            int(self.config["game"]["logical_width"]),
            int(self.config["game"]["logical_height"]),
        )

    # --------------------------------------------------------------- main loop
    def run(self) -> int:
        assert self.capture is not None
        assert self.controller is not None
        assert self.predictor is not None
        self._install_signal_handlers()

        try:
            while not self.stop_requested:
                if time.monotonic() >= self.deadline:
                    self.log.info("duration reached; stopping")
                    break
                self._drain_hotkeys()
                if self.signal_toggle:
                    self.signal_toggle = False
                    self._toggle_arm()
                if self.stop_requested:
                    break
                if self.capture is None:
                    self._capture_failed()
                    if self.capture is None:
                        time.sleep(0.05)
                        continue

                frame = self.capture.wait_for_frame(self.last_seq, timeout=0.1)
                if frame is None:
                    self.controller.release()
                    if not self.capture.running:
                        self._capture_failed()
                    continue
                self.last_seq = frame.seq
                self._process(frame)
        except KeyboardInterrupt:
            self.log.info("interrupted")
        finally:
            self.shutdown()
        return 0

    def _process(self, frame) -> None:
        assert self.capture is not None
        assert self.controller is not None
        assert self.predictor is not None

        now = frame.timestamp
        previous = self._previous_ball(now)
        detection = self.vision.analyze(
            frame.image, previous, self.predictor.tracking_position(now)
        )
        self.last_detection = detection
        self._processed_frames += 1
        elapsed = now - self._last_processed_at
        if elapsed >= 0.5:
            self._loop_fps = self._processed_frames / elapsed
            self._processed_frames = 0
            self._last_processed_at = now

        if detection.ball is not None:
            self.last_ball = detection.ball
            self.last_ball_t = now
        elif now - self.last_ball_t > 0.30:
            self.predictor.reset()

        if detection.state == GameState.PLAYING:
            if detection.ball is not None:
                self.predictor.update(
                    detection.ball[0], detection.ball[1], now
                )
            self.controller.update(detection, self.predictor, now)
            self.game_over_since = None
            self.restart_attempts = 0
        else:
            self.controller.release()
            self.predictor.reset()
            self._handle_round_end(detection, now)

        if self.debug is not None and self.debug.active:
            capture_stats = self.capture.stats()
            control = self.controller.status(now)
            info = {
                "fps": self._loop_fps,
                "capture_age_ms": capture_stats.get("age_ms", 0.0),
                "logical_width": self.config["game"]["logical_width"],
                "logical_height": self.config["game"]["logical_height"],
                "note": "" if self.armed else "OBSERVE (F8 to arm)",
            }
            annotated = annotate(
                frame.image, detection, self.predictor, control, info
            )
            self.debug.publish(annotated)

        if time.monotonic() >= self._next_stats:
            self._next_stats = time.monotonic() + 5.0
            self._log_stats(detection)

    def _handle_round_end(self, detection: Detection, now: float) -> None:
        assert self.controller is not None
        if detection.state != GameState.GAME_OVER_SCREEN:
            self.game_over_since = None
            return
        if self.game_over_since is None:
            self.game_over_since = now
            self.next_restart = now + (
                float(self.config["control"].get("restart_delay_ms", 2200)) / 1000.0
            )
            if self.armed:
                self.log.info("round over; touch released")
            else:
                self.log.info("round over (observing)")
        if (
            self.armed
            and self.auto_restart
            and not isinstance(self.controller.backend, NullBackend)
            and now >= self.next_restart
        ):
            self.restart_attempts += 1
            restart = self.config["input"].get("restart_logical", {"x": 359, "y": 1237})
            self.log.info(
                "auto-restart %d: tapping Play again at %.0f,%.0f",
                self.restart_attempts,
                float(restart["x"]),
                float(restart["y"]),
            )
            self.controller.tap_logical(float(restart["x"]), float(restart["y"]))
            self.next_restart = time.monotonic() + (
                float(self.config["control"].get("restart_retry_ms", 3000)) / 1000.0
            )

    def _previous_ball(self, now: float) -> Optional[tuple[float, float]]:
        if self.last_ball is None or now - self.last_ball_t > 0.25:
            return None
        return self.last_ball

    # ------------------------------------------------------------------ hotkeys
    def _drain_hotkeys(self) -> None:
        if self.hotkeys is None:
            return
        for command in self.hotkeys.poll():
            self._handle_command(command)

    def _handle_command(self, command: str) -> None:
        assert self.controller is not None
        self.log.info("hotkey: %s", command)
        if command == "toggle":
            self._toggle_arm()
        elif command == "debug":
            if self.debug is not None and self.debug.active:
                self.debug.stop()
            else:
                self._start_debug()
        elif command == "recalibrate":
            self._recalibrate()
        elif command == "autorestart":
            self.auto_restart = not self.auto_restart
            self.log.info("auto-restart %s", "enabled" if self.auto_restart else "disabled")
        elif command == "stop":
            self.armed = False
            self.controller.emergency_stop()
            self.log.warning("emergency stop: observation only until F8")
        elif command == "quit":
            self.stop_requested = True
        else:
            self.log.warning("unknown hotkey command %r", command)

    def _toggle_arm(self) -> None:
        assert self.controller is not None
        if self.armed:
            self.armed = False
            self.controller.disarm()
        else:
            if isinstance(self.controller.backend, NullBackend):
                self.log.error("no input backend available; cannot arm")
                return
            self.armed = True
            self.controller.arm()

    # ------------------------------------------------------------- recalibration
    def _recalibrate(self) -> None:
        assert self.controller is not None
        self.log.info("recalibrating capture region and touch mapping...")
        self.controller.release()
        try:
            geometry = resolve_geometry(self.config, self.log)
            if self.config["capture"].get("auto_region", True):
                window = geometry.get("window") or find_window(
                    str(self.config["capture"].get("window_class", "Waydroid"))
                )
            else:
                window = find_window(
                    str(self.config["capture"].get("window_class", "Waydroid"))
                )
            if window is not None:
                geometry["window"] = window
            old_region = self.geometry.get("region")
            new_region = geometry.get("region")
            self.geometry = geometry
            self.window = window
            self.controller.set_touch(geometry["touch"], window)
            apply_touch_mapping(self.config, geometry["touch"])

            if new_region and new_region != old_region:
                self.log.info("capture region changed: %s -> %s", old_region, new_region)
                self._restart_capture()
            else:
                self.log.info("capture region unchanged: %s", new_region)

            frame = self.capture.latest_frame() if self.capture is not None else None
            self.last_detection = self.vision.analyze(frame.image) if frame is not None else None
            measured = self._touch_calibrate() if self.armed else None
            if measured:
                self.geometry["touch"] = measured
                self.controller.set_touch(measured, window)
                apply_touch_mapping(self.config, measured)
                self.log.info("touch mapping updated: %s", measured)
            if update_from_detection(self.config, self.last_detection, self.log):
                self.controller.geometry = PlayfieldGeometry.from_config(self.config)
                self.vision.config.ball_radius = self.controller.geometry.ball_radius
                self.predictor = self._new_predictor()
            save_calibration(self.geometry.get("region"), self.geometry["touch"], self.config)
        except Exception as exc:  # noqa: BLE001 - never kill the bot on F10
            self.log.exception("recalibration failed: %s", exc)
        finally:
            self.controller.release()

    def _touch_calibrate(self) -> Optional[dict]:
        """Measure paddle response at two touch points and fit scale/offset."""
        assert self.controller is not None
        if self.last_detection is None or self.last_detection.state != GameState.PLAYING:
            self.log.info("touch calibration skipped: game is not playing")
            return None
        if isinstance(self.controller.backend, NullBackend):
            return None

        points = (180.0, 540.0)
        measured: list[tuple[int, float]] = []
        for logical_x in points:
            if self._calibration_cancelled():
                return None
            value = self._measure_paddle(logical_x)
            if value is None:
                self.log.warning("touch calibration aborted at x=%.0f", logical_x)
                return None
            measured.append(value)

        (raw1, measured1), (raw2, measured2) = measured
        self.log.debug("calibration sample pairs: %s", measured)
        spread = measured2 - measured1
        if abs(spread) < 80.0:
            self.log.warning(
                "touch calibration rejected: paddle moved only %.1f logical px", spread
            )
            return None
        offset_compensation = (
            float(self.window.get("x", 0))
            if isinstance(self.controller.backend, UinputBackend)
            else 0.0
        )
        strip_raw1 = raw1 - offset_compensation
        strip_raw2 = raw2 - offset_compensation
        scale = (strip_raw2 - strip_raw1) / spread
        offset = strip_raw1 - measured1 * scale
        if not (0.30 <= scale <= 0.90):
            self.log.warning("touch calibration rejected: implausible scale %.3f", scale)
            return None
        if not (-80.0 <= offset <= 260.0):
            self.log.warning("touch calibration rejected: implausible offset %.1f", offset)
            return None
        return {
            "offset_x": round(offset, 4),
            "offset_y": float(self.config["input"].get("touch_offset_y", 0.0)),
            "scale_x": round(scale, 6),
            "scale_y": float(self.config["input"].get("touch_scale_y", 0.534993)),
        }

    def _calibration_cancelled(self) -> bool:
        if self.hotkeys is not None and self.hotkeys.poll_stop():
            self._handle_command("stop")
        return self.stop_requested or not self.armed

    def _measure_paddle(self, logical_x: float) -> Optional[tuple[int, float]]:
        assert self.controller is not None
        assert self.capture is not None
        raw_x, raw_y = self.controller.logical_to_raw(
            logical_x, self.controller.hold_y
        )
        self.controller.hold_raw(raw_x, raw_y)
        seq = self.last_seq
        samples: deque[float] = deque(maxlen=5)
        started = time.monotonic()
        settle_until = started + 0.28
        heartbeat_at = started + self.controller.heartbeat
        while time.monotonic() < started + 0.8:
            if self._calibration_cancelled():
                return None
            if time.monotonic() >= heartbeat_at:
                self.controller.hold_raw(raw_x, raw_y)
                heartbeat_at = time.monotonic() + self.controller.heartbeat
            frame = self.capture.wait_for_frame(seq, timeout=0.025)
            if frame is None:
                continue
            seq = frame.seq
            detection = self.vision.analyze(frame.image)
            if detection.state != GameState.PLAYING:
                self.log.warning("touch calibration interrupted by game state change")
                return None
            if frame.timestamp >= settle_until and detection.paddle_x is not None:
                samples.append(float(detection.paddle_x))
                if len(samples) == samples.maxlen and max(samples) - min(samples) <= 2.0:
                    return raw_x, sorted(samples)[len(samples) // 2]
        return None

    def _restart_capture(self) -> None:
        old = self.capture
        if old is not None:
            try:
                old.stop()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.capture = self._open_capture()
            self.last_seq = 0
            self.last_detection = None
            self.last_ball = None
            self.predictor = self._new_predictor()
            if self.debug is not None and self.debug.active:
                self.debug.stop()
                self._start_debug()
        except CaptureError as exc:
            self.log.error("could not restart capture: %s", exc)
            self.capture = None
            self._next_capture_retry = time.monotonic() + 2.0

    def _capture_failed(self) -> None:
        if self.controller is not None:
            self.controller.release()
        if not bool(self.config["capture"].get("restart_on_failure", True)):
            self.stop_requested = True
            return
        now = time.monotonic()
        if now < self._next_capture_retry:
            return
        self._next_capture_retry = now + 2.0
        self.log.warning("restarting capture: %s", getattr(self.capture, "last_error", None))
        self._restart_capture()

    # -------------------------------------------------------------------- stats
    def _log_stats(self, detection: Detection) -> None:
        assert self.capture is not None
        assert self.controller is not None
        assert self.predictor is not None
        stats = self.capture.stats()
        control = self.controller.status()
        intercept = self.predictor.intercept()
        self.log.info(
            "%s | capture %.1f fps %.0fms | loop %.1f fps | ball %s v %.0f | hit %s | %s %s | sends %d",
            detection.state.value,
            stats.get("fps", 0.0),
            stats.get("age_ms", 0.0),
            self._loop_fps,
            f"{detection.ball[0]:.0f},{detection.ball[1]:.0f}" if detection.ball else "-",
            self.predictor.speed,
            f"{intercept.x:.0f}@{intercept.t * 1000:.0f}ms" if intercept else "-",
            control.backend,
            "armed" if control.armed else "observe",
            control.sends,
        )

    # ------------------------------------------------------------------- signals
    def _install_signal_handlers(self) -> None:
        def stop(signum, _frame):
            self.log.info("signal %s received; stopping", signum)
            self.stop_requested = True

        def toggle(signum, _frame):
            self.signal_toggle = True

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        try:
            signal.signal(signal.SIGUSR1, toggle)
        except (OSError, ValueError):
            pass

    def shutdown(self) -> None:
        self.log.info("shutting down")
        if self.controller is not None:
            self.controller.close()
            self.controller = None
        if self.hotkeys is not None:
            self.hotkeys.close()
            self.hotkeys = None
        if self.debug is not None:
            self.debug.stop()
            self.debug = None
        if self.capture is not None:
            self.capture.stop()
            self.capture = None
        self.log.info("stopped; touch released")


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args)
    bot = EmojiBot(args)
    try:
        bot.start()
    except (CaptureError, BackendError, OSError) as exc:
        logging.getLogger("emoji-bot").error("startup failed: %s", exc)
        bot.shutdown()
        return 1
    return bot.run()


if __name__ == "__main__":
    sys.exit(main())
