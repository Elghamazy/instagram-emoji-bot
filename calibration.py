"""Window discovery, capture-region mapping and quick calibration.

Waydroid scales Android's logical 718 x 1342 display into a centered strip
inside its 664 x 718 host window.  This module finds the Waydroid window via
Hyprland's IPC, computes the strip geometry, and optionally validates it by
looking for the yellow playfield or the pink game-over screen in a grim
screenshot.  The strip geometry also gives the mapping from logical game
coordinates to the raw tablet coordinates used by the input helper.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import time
from typing import Optional

import cv2
import numpy as np


def _run(command: list[str], timeout: float = 3.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def hyprctl_json(*args: str) -> Optional[dict | list]:
    try:
        result = _run(["hyprctl", "-j", *args])
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return None


def find_window(window_class: str = "Waydroid") -> Optional[dict]:
    clients = hyprctl_json("clients")
    if not isinstance(clients, list):
        return None
    exact = None
    partial = None
    for client in clients:
        if client.get("mapped") is False:
            continue
        cls = str(client.get("class", ""))
        if cls == window_class:
            exact = client
            break
        if window_class.lower() in cls.lower() and partial is None:
            partial = client
    client = exact or partial
    if client is None:
        return None
    at = client.get("at") or [0, 0]
    size = client.get("size") or [0, 0]
    if len(at) < 2 or len(size) < 2:
        return None
    return {
        "class": client.get("class"),
        "title": client.get("title"),
        "x": int(at[0]),
        "y": int(at[1]),
        "width": int(size[0]),
        "height": int(size[1]),
        "workspace": (client.get("workspace") or {}).get("name"),
    }


def monitor_size() -> tuple[int, int]:
    monitors = hyprctl_json("monitors")
    if isinstance(monitors, list) and monitors:
        for monitor in monitors:
            if monitor.get("focused"):
                return int(monitor.get("width", 1366)), int(monitor.get("height", 768))
        monitor = monitors[0]
        return int(monitor.get("width", 1366)), int(monitor.get("height", 768))
    return 1366, 768


def strip_geometry(
    window: dict, logical_width: int, logical_height: int
) -> Optional[dict]:
    """Compute the centered game strip and logical->raw touch mapping."""
    ww, wh = int(window["width"]), int(window["height"])
    if ww <= 0 or wh <= 0:
        return None
    scale = min(ww / float(logical_width), wh / float(logical_height))
    strip_w = max(1, int(round(logical_width * scale)))
    strip_h = max(1, int(round(logical_height * scale)))
    strip_x = (ww - strip_w) // 2
    strip_y = (wh - strip_h) // 2
    return {
        "region": {
            "x": int(window["x"]) + strip_x,
            "y": int(window["y"]) + strip_y,
            "width": strip_w,
            "height": strip_h,
        },
        "touch": {
            "offset_x": float(strip_x),
            "offset_y": float(strip_y),
            "scale_x": strip_w / float(logical_width),
            "scale_y": strip_h / float(logical_height),
        },
        "strip": {
            "x": strip_x,
            "y": strip_y,
            "width": strip_w,
            "height": strip_h,
        },
        "source": "geometry",
    }


def strip_matches_expected(
    region: dict, expected: dict, tolerance: int = 6
) -> bool:
    """True when a colour-detected strip is within a few pixels of geometry.

    Screenshots of the pink game-over screen exclude Android's bottom
    navigation bar, which can shrink the detected strip by ~50 px while still
    passing a loose aspect-ratio check.  Such a region would crop the paddle
    and break the touch Y mapping, so only near-exact matches are accepted.
    """
    keys = ("x", "y", "width", "height")
    return all(
        abs(int(region[key]) - int(expected[key])) <= tolerance for key in keys
    )


def detect_strip_by_color(
    window: dict,
    logical_width: int,
    logical_height: int,
    logger: Optional[logging.Logger] = None,
) -> Optional[dict]:
    """Screenshot the window and locate the actual game strip by colour."""
    log = logger or logging.getLogger(__name__)
    if not shutil_which("grim"):
        return None
    ww, wh = int(window["width"]), int(window["height"])
    geometry = strip_geometry(window, logical_width, logical_height)
    if geometry is None:
        return None

    tmp = tempfile.NamedTemporaryFile(prefix="emoji-bot-region-", suffix=".png", delete=False)
    tmp.close()
    try:
        result = _run(
            [
                "grim",
                "-g",
                f"{window['x']},{window['y']} {ww}x{wh}",
                tmp.name,
            ],
            timeout=4.0,
        )
        if result.returncode != 0:
            log.debug("grim region detection failed: %s", result.stderr.strip())
            return None
        image = cv2.imread(tmp.name)
        if image is None:
            return None
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        yellow = (
            (hsv[:, :, 0] >= 18)
            & (hsv[:, :, 0] <= 42)
            & (hsv[:, :, 1] >= 50)
            & (hsv[:, :, 2] >= 150)
        )
        purple = (
            (hsv[:, :, 0] >= 130)
            & (hsv[:, :, 0] <= 175)
            & (hsv[:, :, 1] >= 70)
            & (hsv[:, :, 2] >= 80)
        )
        field = yellow | purple
        if not field.any():
            return None
        col_fraction = field.mean(axis=0)
        row_fraction = field.mean(axis=1)
        columns = np.where(col_fraction > 0.50)[0]
        rows = np.where(row_fraction > 0.50)[0]
        if columns.size == 0 or rows.size == 0:
            return None

        def longest_run(indices: np.ndarray) -> tuple[int, int]:
            best_start = best_end = int(indices[0])
            start = prev = int(indices[0])
            for value in indices[1:]:
                value = int(value)
                if value == prev + 1:
                    prev = value
                    continue
                if prev - start > best_end - best_start:
                    best_start, best_end = start, prev
                start = prev = value
            if prev - start > best_end - best_start:
                best_start, best_end = start, prev
            return best_start, best_end

        x0, x1 = longest_run(columns)
        y0, y1 = longest_run(rows)
        width = x1 - x0 + 1
        height = y1 - y0 + 1
        if width < ww * 0.30 or height < wh * 0.5:
            return None
        aspect = width / float(height)
        expected = logical_width / float(logical_height)
        if abs(aspect - expected) / expected > 0.08:
            # The colour mask probably picked up a chat image or a notification.
            log.debug(
                "region detection aspect %.3f does not match %.3f", aspect, expected
            )
            geometry["window"] = window
            return geometry

        candidate = {"x": x0, "y": y0, "width": width, "height": height}
        if not strip_matches_expected(candidate, geometry["strip"]):
            # UIKit bars, rounded window corners and animation frames can trim
            # the colour field.  A cropped strip breaks the Y scale and can
            # hide the paddle, so prefer the mathematically centered geometry.
            log.info(
                "colour strip %dx%d at %d,%d differs from expected %dx%d at %d,%d; "
                "using centered geometry",
                width,
                height,
                x0,
                y0,
                geometry["strip"]["width"],
                geometry["strip"]["height"],
                geometry["strip"]["x"],
                geometry["strip"]["y"],
            )
            geometry["window"] = window
            return geometry

        region = {
            "x": int(window["x"]) + x0,
            "y": int(window["y"]) + y0,
            "width": int(width),
            "height": int(height),
        }
        touch = {
            "offset_x": float(x0),
            "offset_y": float(y0),
            "scale_x": width / float(logical_width),
            "scale_y": height / float(logical_height),
        }
        log.info(
            "detected game strip by colour: host region %s (%dx%d)", region, width, height
        )
        return {
            "region": region,
            "touch": touch,
            "strip": {"x": x0, "y": y0, "width": width, "height": height},
            "window": window,
            "source": "colour",
        }
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def shutil_which(name: str) -> Optional[str]:
    from shutil import which

    return which(name)


def resolve_geometry(
    config: dict,
    logger: Optional[logging.Logger] = None,
    allow_saved: bool = True,
) -> dict:
    """Return region + touch mapping for this launch.

    The result always contains ``region`` (host pixels, used by wf-recorder)
    and ``touch`` (logical -> raw tablet coordinates).
    """
    log = logger or logging.getLogger(__name__)
    capture = config["capture"]
    logical_width = int(config["game"]["logical_width"])
    logical_height = int(config["game"]["logical_height"])

    window = find_window(str(capture.get("window_class", "Waydroid")))
    auto = bool(capture.get("auto_region", True))
    if window is not None and auto:
        geometry = strip_geometry(window, logical_width, logical_height)
        detected = detect_strip_by_color(window, logical_width, logical_height, log)
        if detected is not None:
            return detected
        if geometry is not None:
            log.info(
                "using centered strip geometry for window %s at %d,%d %dx%d",
                window.get("class"),
                window["x"],
                window["y"],
                window["width"],
                window["height"],
            )
            geometry["window"] = window
            return geometry

    configured = capture.get("region")
    if isinstance(configured, dict) and configured.get("width"):
        region = {
            "x": int(configured.get("x", 0)),
            "y": int(configured.get("y", 0)),
            "width": int(configured["width"]),
            "height": int(configured["height"]),
        }
        touch = {
            "offset_x": float(config["input"].get("touch_offset_x", 140.0)),
            "offset_y": float(config["input"].get("touch_offset_y", 0.0)),
            "scale_x": float(config["input"].get("touch_scale_x", 384.0 / 718.0)),
            "scale_y": float(config["input"].get("touch_scale_y", 718.0 / 1342.0)),
        }
        return {"region": region, "touch": touch, "source": "config"}

    if allow_saved:
        saved = load_calibration()
        if saved.get("capture_region") and saved.get("touch"):
            log.info("using saved calibration region (window not found)")
            return {
                "region": saved["capture_region"],
                "touch": saved["touch"],
                "source": "saved",
            }

    return {
        "region": None,
        "touch": {
            "offset_x": float(config["input"].get("touch_offset_x", 140.0)),
            "offset_y": float(config["input"].get("touch_offset_y", 0.0)),
            "scale_x": float(config["input"].get("touch_scale_x", 384.0 / 718.0)),
            "scale_y": float(config["input"].get("touch_scale_y", 718.0 / 1342.0)),
        },
        "source": "none",
    }


def apply_touch_mapping(config: dict, touch: dict) -> None:
    input_cfg = config["input"]
    input_cfg["touch_offset_x"] = float(touch["offset_x"])
    input_cfg["touch_offset_y"] = float(touch["offset_y"])
    input_cfg["touch_scale_x"] = float(touch["scale_x"])
    input_cfg["touch_scale_y"] = float(touch["scale_y"])


def update_from_detection(config: dict, detection, logger: Optional[logging.Logger] = None) -> bool:
    """Refine paddle/ball geometry from a live playing-frame detection."""
    log = logger or logging.getLogger(__name__)
    if detection is None or getattr(detection, "state", None) is None:
        return False
    from vision import GameState

    if detection.state != GameState.PLAYING:
        return False
    changed = False
    paddle = config["game"]["paddle"]
    ball = config["game"]["ball"]
    if detection.paddle_width and detection.paddle_height and detection.paddle_capture_y:
        # Whole-frame dimensions are available via the detection object.
        scale_y = detection.frame_height / float(config["game"]["logical_height"])
        paddle["width"] = round(float(detection.paddle_width), 2)
        paddle["height"] = round(float(detection.paddle_height), 2)
        center_y = float(detection.paddle_capture_y) / scale_y
        paddle["center_y"] = round(center_y, 2)
        paddle["collision_y"] = round(
            center_y - float(detection.paddle_height) / 2.0 - float(ball["radius"]), 2
        )
        changed = True
    if detection.ball_bbox is not None:
        x, y, w, h = detection.ball_bbox
        if w > 4 and h > 4:
            scale = detection.frame_width / float(config["game"]["logical_width"])
            estimated = ((w + h) / 4.0) / scale
            ball["radius"] = round(float(estimated), 2)
            changed = True
    if changed:
        log.info(
            "calibrated paddle width=%.1f height=%.1f collision_y=%.1f ball_radius=%.1f",
            paddle["width"],
            paddle["height"],
            paddle["collision_y"],
            ball["radius"],
        )
    return changed


def calibration_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


def load_calibration(path: Optional[str] = None) -> dict:
    target = path or calibration_path()
    try:
        with open(target, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def save_calibration(
    region: Optional[dict],
    touch: Optional[dict],
    config: dict,
    path: Optional[str] = None,
) -> None:
    target = path or calibration_path()
    payload = {
        "version": 1,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "capture_region": region,
        "touch": touch,
        "game": {
            "paddle": dict(config["game"]["paddle"]),
            "ball": dict(config["game"]["ball"]),
            "playfield": dict(config["game"]["playfield"]),
        },
    }
    try:
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
    except OSError:
        pass


def apply_saved_calibration(config: dict, saved: dict) -> None:
    """Apply saved paddle/ball measurements in place (best effort)."""
    game = saved.get("game")
    if not isinstance(game, dict):
        return
    # Recalibration measures the paddle and heart, not the wall positions.
    # Keep the configured wall geometry when loading a calibration snapshot.
    for section in ("paddle", "ball"):
        values = game.get(section)
        if isinstance(values, dict):
            config["game"][section].update(
                {key: value for key, value in values.items() if key not in ("min_center_x", "max_center_x")}
            )
