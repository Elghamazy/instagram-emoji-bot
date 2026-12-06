"""Debug overlay and floating preview window.

OpenCV in this environment is built without a GUI (``GUI: NONE``), so the
preview is a persistent ``ffplay`` process fed raw BGR frames over a pipe.
A runtime Hyprland window rule floats it on the left side of the screen, away
from the game capture region.  A tiled debug window would resize Waydroid and
invalidate the capture geometry.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from typing import Optional

import cv2
import numpy as np

from controller import ControlStatus
from physics import BallPredictor
from vision import Detection, GameState

FONT = cv2.FONT_HERSHEY_SIMPLEX
RULE_NAME = "emoji-bot-debug"


def _hyprctl_eval(code: str, timeout: float = 2.0) -> bool:
    try:
        result = subprocess.run(
            ["hyprctl", "eval", code],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.returncode != 0:
        return False
    output = (result.stdout or "") + (result.stderr or "")
    if "error" in output.lower():
        return False
    return True


def _text(
    frame: np.ndarray,
    value: str,
    x: int,
    y: int,
    color: tuple[int, int, int] = (245, 245, 245),
    scale: float = 0.42,
    thickness: int = 1,
) -> None:
    cv2.putText(frame, value, (x, y), FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, value, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def annotate(
    frame: np.ndarray,
    detection: Optional[Detection] = None,
    predictor: Optional[BallPredictor] = None,
    control: Optional[ControlStatus] = None,
    info: Optional[dict] = None,
    draw_masks: bool = False,
    purple_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return an annotated copy of a capture-resolution BGR frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    logical_w = float(info.get("logical_width", 718)) if info else 718.0
    logical_h = float(info.get("logical_height", 1342)) if info else 1342.0
    sx = w / logical_w
    sy = h / logical_h

    if draw_masks and purple_mask is not None:
        tint = np.zeros_like(out)
        tint[:, :, 2] = 255
        mask = purple_mask > 0
        out[mask] = cv2.addWeighted(out, 0.55, tint, 0.45, 0)[mask]

    # Playfield and collision plane.
    cv2.line(
        out,
        (0, int(1225 * sy)),
        (w - 1, int(1225 * sy)),
        (60, 80, 200),
        1,
    )

    if detection is not None:
        if detection.ball_bbox is not None:
            x, y, bw, bh = detection.ball_bbox
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (255, 180, 40), 1)
            if detection.ball is not None:
                cv2.circle(
                    out,
                    (int(detection.ball[0] * sx), int(detection.ball[1] * sy)),
                    3,
                    (255, 255, 0),
                    -1,
                )
        if detection.paddle_bbox is not None:
            x, y, bw, bh = detection.paddle_bbox
            cv2.rectangle(out, (x, y), (x + bw, y + bh), (80, 230, 80), 1)

    if predictor is not None and predictor.ready:
        intercept = predictor.intercept()
        if intercept is not None:
            ix = int(max(0, min(w - 1, intercept.x * sx)))
            cv2.line(out, (ix, 0), (ix, h - 1), (90, 220, 90), 1)
        predicted = predictor.predicted_position(0.25)
        if predicted is not None:
            px = int(max(0, min(w - 1, predicted[0] * sx)))
            py = int(max(0, min(h - 1, predicted[1] * sy)))
            cv2.circle(out, (px, py), 5, (0, 200, 255), 1)

    if control is not None and control.target is not None:
        tx = int(max(0, min(w - 1, control.target * sx)))
        cv2.line(out, (tx, int(h * 0.82)), (tx, h - 1), (0, 255, 120), 1)
        _text(out, f"target {control.target:.0f}", max(2, tx - 36), int(h * 0.86), (0, 255, 120), 0.34)

    # HUD panel.
    lines: list[tuple[str, tuple[int, int, int]]] = []
    if detection is not None:
        color = {
            GameState.PLAYING: (80, 235, 80),
            GameState.GAME_OVER_BURST: (0, 180, 255),
            GameState.GAME_OVER_SCREEN: (220, 120, 255),
            GameState.OTHER: (200, 200, 200),
        }.get(detection.state, (200, 200, 200))
        lines.append((f"{detection.state.value}", color))
        if detection.ball is not None:
            lines.append(
                (
                    f"ball {detection.ball[0]:.0f},{detection.ball[1]:.0f}",
                    (255, 230, 120),
                )
            )
        if detection.paddle_x is not None:
            lines.append((f"paddle {detection.paddle_x:.0f}", (120, 235, 120)))
    if predictor is not None:
        lines.append(
            (
                f"v {predictor.vx:+.0f},{predictor.vy:+.0f} n={predictor.samples}",
                (230, 230, 230),
            )
        )
        intercept = predictor.intercept()
        if intercept is not None:
            lines.append(
                (f"hit x={intercept.x:.0f} t={intercept.t * 1000:.0f}ms", (255, 255, 160))
            )
    if control is not None:
        state = "ARMED" if control.armed else "observe"
        lines.append(
            (
                f"{state} {control.backend} down={int(control.down)}",
                (80, 235, 80) if control.armed else (200, 200, 200),
            )
        )
        lines.append(
            (
                f"sends {control.sends} raw={control.raw}",
                (200, 200, 200),
            )
        )
    if info:
        lines.append(
            (
                f"{info.get('fps', 0):.1f} fps cap {info.get('capture_age_ms', 0):.0f}ms",
                (190, 230, 255),
            )
        )
        if info.get("note"):
            lines.append((str(info["note"]), (0, 200, 255)))

    panel_h = 10 + 13 * len(lines)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w - 1, panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.55, out, 0.45, 0, out)
    y = 15
    for text, color in lines:
        _text(out, text, 5, y, color, 0.40)
        y += 13
    return out


class DebugView:
    """Persistent ffplay preview with a Hyprland float rule."""

    def __init__(
        self,
        video_width: int,
        video_height: int,
        display_width: int = 384,
        display_height: int = 718,
        fps: int = 30,
        window_x: int = 12,
        window_y: int = 38,
        title: str = "Emoji Bot Debug",
        window_class: str = "ffplay",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.video_width = int(video_width)
        self.video_height = int(video_height)
        self.display_width = int(display_width)
        self.display_height = int(display_height)
        self.fps = max(1, int(fps))
        self.window_x = int(window_x)
        self.window_y = int(window_y)
        self.title = title
        self.window_class = window_class
        self.log = logger or logging.getLogger(__name__)
        self._proc: Optional[subprocess.Popen] = None
        self._writer: Optional[threading.Thread] = None
        self._stderr: Optional[threading.Thread] = None
        self._writer_stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._seq = 0
        self._written = 0
        self._closed = True
        self._rule = False

    @property
    def active(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> bool:
        if self.active:
            return True
        if shutil.which("ffplay") is None:
            self.log.error("ffplay not found; debug preview unavailable")
            return False
        self._apply_rule()
        command = [
            "ffplay",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{self.video_width}x{self.video_height}",
            "-framerate",
            str(self.fps),
            "-x",
            str(self.display_width),
            "-y",
            str(self.display_height),
            "-noborder",
            "-window_title",
            self.title,
            "-i",
            "-",
        ]
        self.log.info("starting debug preview: %s", " ".join(command))
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                bufsize=0,
                start_new_session=True,
            )
        except OSError as exc:
            self.log.error("could not start ffplay: %s", exc)
            self._clear_rule()
            self._proc = None
            return False
        self._closed = False
        self._written = 0
        self._writer_stop = threading.Event()
        self._writer = threading.Thread(
            target=self._write_loop,
            args=(self._proc, self._writer_stop),
            name="debug-writer",
            daemon=True,
        )
        self._writer.start()
        self._stderr = threading.Thread(
            target=self._stderr_loop, args=(self._proc,), name="debug-stderr", daemon=True
        )
        self._stderr.start()
        return True

    def stop(self) -> None:
        """Reap ffplay off the control loop so F9 doesn't interrupt aiming."""
        if self._proc is None and not self._rule:
            return
        self._closed = True
        self._writer_stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            threading.Thread(
                target=self._close_process, args=(proc,), name="debug-cleanup", daemon=False
            ).start()
        self._clear_rule()
        self.log.info("debug preview stopped")

    @staticmethod
    def _close_process(proc: subprocess.Popen) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=0.15)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            proc.kill()
        finally:
            proc.wait()
            for stream in (proc.stdin, proc.stderr):
                if stream is not None:
                    stream.close()

    def toggle(self) -> bool:
        if self.active:
            self.stop()
            return False
        return self.start()

    def publish(self, frame: np.ndarray) -> None:
        """Hand over the newest annotated frame (never blocks)."""
        if self._closed:
            return
        with self._lock:
            self._latest = frame
            self._seq += 1

    def _write_loop(
        self, proc: subprocess.Popen, stop_event: threading.Event
    ) -> None:
        interval = 1.0 / self.fps
        while not stop_event.wait(interval):
            with self._lock:
                frame = self._latest
                seq = self._seq
            if frame is None or seq == self._written:
                continue
            if self._proc is not proc or proc.stdin is None:
                break
            try:
                proc.stdin.write(frame.tobytes())
                proc.stdin.flush()
                self._written = seq
            except (BrokenPipeError, OSError, ValueError) as exc:
                if not stop_event.is_set():
                    self.log.warning("debug preview pipe closed: %s", exc)
                break

    def _stderr_loop(self, proc: subprocess.Popen) -> None:
        if proc.stderr is None:
            return
        try:
            for raw_line in iter(proc.stderr.readline, b""):
                line = raw_line.decode("utf-8", "replace").strip()
                if line and "error" in line.lower():
                    self.log.warning("ffplay: %s", line)
        except (OSError, ValueError):
            pass

    def _apply_rule(self) -> None:
        code = (
            'hl.window_rule({ name = "'
            + RULE_NAME
            + '", enabled = true, match = { class = "'
            + self.window_class
            + '" }, float = true, size = "'
            + f"{self.display_width} {self.display_height}"
            + '", move = "'
            + f"{self.window_x} {self.window_y}"
            + '" })'
        )
        self._rule = _hyprctl_eval(code)
        if not self._rule:
            self.log.warning(
                "could not install Hyprland debug window rule; "
                "the preview may open tiled and disturb the capture region"
            )

    def _clear_rule(self) -> None:
        if self._rule:
            _hyprctl_eval(
                'hl.window_rule({ name = "' + RULE_NAME + '", enabled = false })'
            )
            self._rule = False
