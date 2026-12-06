"""OpenCV game-state, ball and paddle detection.

The bot works on the host-resolution capture strip (normally 384 x 718) but
reports all positions in *logical game pixels* (718 x 1342).  Keeping the
vision output in the game's own coordinate space means the same physics and
input mapping work for both the low-latency Wayland capture and the ADB
screenrecord fallback (which delivers full 718 x 1342 frames).

Performance matters here: the control loop only has 16.7 ms per frame.  State
fractions are sampled on every fourth row/column, the ball is found with
contours inside the playfield ROI (not a full-frame label pass), and the
game-over caption is only inspected when the paddle is missing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np


class GameState(str, Enum):
    PLAYING = "playing"
    GAME_OVER_BURST = "game_over_burst"
    GAME_OVER_SCREEN = "game_over_screen"
    OTHER = "other"


@dataclass
class Detection:
    state: GameState
    frame_width: int
    frame_height: int
    yellow_fraction: float = 0.0
    purple_fraction: float = 0.0
    game_over_text: bool = False
    paddle_present: bool = False
    # All positions below are logical game pixels unless named *_capture.
    ball: Optional[tuple[float, float]] = None
    ball_capture: Optional[tuple[float, float]] = None
    ball_bbox: Optional[tuple[int, int, int, int]] = None  # capture px: x, y, w, h
    paddle_x: Optional[float] = None
    paddle_capture_y: Optional[float] = None
    paddle_bbox: Optional[tuple[int, int, int, int]] = None  # capture px
    paddle_width: Optional[float] = None
    paddle_height: Optional[float] = None

    def logical_to_capture_x(self, x: float) -> float:
        return x * self.frame_width / 718.0

    def logical_to_capture_y(self, y: float) -> float:
        return y * self.frame_height / 1342.0


@dataclass
class VisionConfig:
    logical_width: int = 718
    logical_height: int = 1342
    ball_radius: float = 18.0
    paddle_width: float = 113.0
    paddle_height: float = 45.0
    min_yellow_fraction: float = 0.42
    min_purple_fraction: float = 0.55
    # BGR predicates for the yellow playfield.  The field pulses between bright
    # yellow and a golden/orange tone (green ~= 179), so the green floor is
    # deliberately below the bright-field value.  White UI still fails the
    # blue ceiling and the pink screen fails the green floor.
    yellow_b_max: int = 185
    yellow_g_min: int = 150
    yellow_r_min: int = 200
    # BGR range for the magenta/purple heart and the pink game-over screen.
    purple_bgr_min: tuple[int, int, int] = (70, 0, 90)
    purple_bgr_max: tuple[int, int, int] = (255, 150, 255)
    purple_g_ratio: float = 0.75
    sample_step: int = 4
    paddle_gray_max: int = 70
    debug_masks: bool = False


class GameVision:
    """Detect the game state, heart ball and paddle in a BGR frame."""

    def __init__(self, config: VisionConfig) -> None:
        self.config = config
        self._ball_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._paddle_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        self._text_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))

    # ------------------------------------------------------------------ public
    def analyze(
        self,
        frame: np.ndarray,
        previous_ball: Optional[tuple[float, float]] = None,
        expected_ball: Optional[tuple[float, float]] = None,
    ) -> Detection:
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("expected a BGR frame")
        frame = frame[:, :, :3]
        h, w = frame.shape[:2]
        result = Detection(state=GameState.OTHER, frame_width=w, frame_height=h)

        yellow_fraction, purple_fraction = self._state_fractions(frame)
        result.yellow_fraction = yellow_fraction
        result.purple_fraction = purple_fraction

        if purple_fraction >= self.config.min_purple_fraction and self._has_replay_button(frame):
            result.state = GameState.GAME_OVER_SCREEN
            return result
        background = None
        if yellow_fraction < self.config.min_yellow_fraction:
            # The live field changes colour and eventually becomes as pink
            # as the result screen. A coherent solid field plus game objects
            # is a better cue than a fixed list of hues.
            background = self._uniform_playfield(frame, tracking=expected_ball is not None)
            if background is None:
                return result

        paddle = self._find_paddle(frame)
        if paddle is not None:
            x, y, pw, ph = paddle
            result.paddle_present = True
            result.paddle_bbox = paddle
            result.paddle_x = (x + pw / 2.0) * self.config.logical_width / w
            result.paddle_capture_y = y + ph / 2.0
            result.paddle_width = pw * self.config.logical_width / w
            result.paddle_height = ph * self.config.logical_height / h

        # The end-of-round burst removes the paddle, but so does the first
        # frame of a fresh round before the player touches the screen.  The
        # dark "Game Over" caption is the reliable discriminator, and checking
        # it only when the paddle is absent saves ~1.5 ms during play.
        if paddle is None:
            result.game_over_text = self._has_game_over_text(frame)

        ball = self._find_ball(frame, previous_ball, background, expected_ball)
        if ball is not None:
            result.ball_capture = ball[0]
            result.ball_bbox = ball[1]
            result.ball = (
                ball[0][0] * self.config.logical_width / w,
                ball[0][1] * self.config.logical_height / h,
            )

        if result.game_over_text:
            result.state = GameState.GAME_OVER_BURST
        elif background is None or paddle is not None or ball is not None:
            result.state = GameState.PLAYING
        return result

    # ------------------------------------------------------------------ state
    def _state_fractions(self, frame: np.ndarray) -> tuple[float, float]:
        step = max(1, int(self.config.sample_step))
        sample = frame[::step, ::step]
        b = sample[:, :, 0].astype(np.int16)
        g = sample[:, :, 1].astype(np.int16)
        r = sample[:, :, 2].astype(np.int16)

        yellow = (r > self.config.yellow_r_min) & (
            g > self.config.yellow_g_min
        ) & (b < self.config.yellow_b_max)
        # Magenta/purple: both red and blue are strong, green is low.  In BGR
        # this avoids a full-frame HSV conversion and still separates the pink
        # game-over screen from the yellow field.
        ratio = self.config.purple_g_ratio
        purple = (
            (b > self.config.purple_bgr_min[0])
            & (g > self.config.purple_bgr_min[1])
            & (r > self.config.purple_bgr_min[2])
            & (b <= self.config.purple_bgr_max[0])
            & (g <= self.config.purple_bgr_max[1])
            & (r <= self.config.purple_bgr_max[2])
            & (g < ratio * b)
            & (g < ratio * r)
        )
        total = float(yellow.size)
        return (
            float(np.count_nonzero(yellow)) / total,
            float(np.count_nonzero(purple)) / total,
        )

    @staticmethod
    def _has_replay_button(frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        button_rows = frame[int(h * 0.89):int(h * 0.96)]
        if button_rows.size == 0:
            return False
        white = cv2.inRange(button_rows, (225, 225, 225), (255, 255, 255))
        # Text interrupts the button's center rows; the top and bottom rows
        # still contain a nearly uninterrupted white band.
        return bool(np.max(np.count_nonzero(white, axis=1)) >= 0.44 * w)

    @staticmethod
    def _uniform_playfield(frame: np.ndarray, tracking: bool = False) -> Optional[np.ndarray]:
        sample = frame[::12, ::12].reshape(-1, 3).astype(np.int16)
        background = np.median(sample, axis=0).astype(np.int16)
        # Some of the palette changes go through almost-gray frames. Once
        # tracking is established, use uniformity and the objects in the
        # scene rather than requiring a brightly saturated color.
        if not tracking and (background.max() < 180 or np.ptp(background) < 28):
            return None
        similar = np.all(np.abs(sample - background) <= 18, axis=1)
        return background if similar.mean() >= 0.83 else None

    # ------------------------------------------------------------------- parts
    def _find_paddle(self, frame: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        y0 = int(h * 0.82)
        crop = frame[y0:, :, :]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(
            gray, self.config.paddle_gray_max - 1, 255, cv2.THRESH_BINARY_INV
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._paddle_kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = 0.0
        expected_width = self.config.paddle_width * w / self.config.logical_width
        expected_height = self.config.paddle_height * h / self.config.logical_height
        min_width = max(6, int(expected_width * 0.54))
        max_width = max(min_width, int(expected_width * 1.7))
        min_height = max(3, int(expected_height * 0.36))
        max_height = max(min_height, int(expected_height * 2.2))
        min_area = max(10.0, expected_width * expected_height * 0.17)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if not (min_width <= bw <= max_width and min_height <= bh <= max_height):
                continue
            if bw < 1.6 * bh:
                continue
            # Paddle lives near the very bottom of the playfield.
            if y + y0 + bh < h * 0.86:
                continue
            area = cv2.contourArea(contour)
            if area >= min_area and area > best_area:
                best_area = area
                best = (x, y + y0, bw, bh)
        return best

    def _has_game_over_text(self, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        y0 = int(h * 0.30)
        y1 = int(h * 0.72)
        crop = frame[y0:y1, :, :]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mask = (gray < 80).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._text_kernel)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        min_width = int(w * 0.25)
        for index in range(1, count):
            _x, _y, bw, bh, area = stats[index]
            if bw >= min_width and 10 <= bh <= int(h * 0.09) and area >= 350:
                if bw / max(1.0, bh) >= 2.2:
                    return True
        return False

    def _find_ball(
        self,
        frame: np.ndarray,
        previous_ball: Optional[tuple[float, float]],
        background: Optional[np.ndarray] = None,
        expected_ball: Optional[tuple[float, float]] = None,
    ) -> Optional[tuple[tuple[float, float], tuple[int, int, int, int]]]:
        h, w = frame.shape[:2]
        scale_x = w / self.config.logical_width
        scale_y = h / self.config.logical_height
        expected = None
        if expected_ball is not None:
            px = expected_ball[0] * scale_x
            py = expected_ball[1] * scale_y
            expected = (px, py)
            # Around late-game wall bounces, the full heart can briefly leave
            # the usual playfield. Include the overshoot in a small search
            # window without adding status icons to the full-frame scan.
            radius = max(12, round(87 * max(scale_x, scale_y)))
            x0, x1 = max(0, int(px) - radius), min(w, int(px) + radius)
            y0, y1 = max(0, int(py) - radius), min(int(h * 0.954), int(py) + radius)
            if x1 > x0 and y1 > y0:
                ball = self._find_ball_in_roi(frame, (x0, y0, x1, y1), background, expected)
                if ball is not None:
                    return ball

        if expected is None and previous_ball is not None:
            expected = (previous_ball[0] * scale_x, previous_ball[1] * scale_y)
        return self._find_ball_in_roi(
            frame, (0, int(h * 0.09), w, int(h * 0.94)), background, expected
        )

    def _find_ball_in_roi(
        self,
        frame: np.ndarray,
        bounds: tuple[int, int, int, int],
        background: Optional[np.ndarray],
        expected: Optional[tuple[float, float]],
    ) -> Optional[tuple[tuple[float, float], tuple[int, int, int, int]]]:
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = bounds
        if y1 <= y0 or x1 <= x0:
            return None
        roi = frame[y0:y1, x0:x1]
        logical_scale = w / self.config.logical_width
        diameter = 2.0 * self.config.ball_radius * logical_scale
        mask = cv2.inRange(
            roi, self.config.purple_bgr_min, self.config.purple_bgr_max
        )
        if background is not None:
            lower = tuple(float(value) for value in np.maximum(background - 18, 0))
            upper = tuple(float(value) for value in np.minimum(background + 18, 255))
            field = cv2.inRange(roi, lower, upper)
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(field))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._ball_kernel)
        if diameter >= 10.0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._ball_kernel)
        contours, _hierarchy = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None

        # Expected heart diameter in this frame's pixels.
        min_side = diameter * 0.55
        max_side = diameter * 1.75
        min_area = diameter * diameter * 0.20
        max_area = diameter * diameter * 2.2

        candidates: list[tuple[float, float, float, int, int, int, int]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, bw, bh = cv2.boundingRect(contour)
            absolute_x = x + x0
            absolute_y = y + y0
            if ((x == 0 and x0 > 0) or (x + bw == x1 - x0 and x1 < w)
                    or (y == 0 and y0 > 0) or y + bh == y1 - y0):
                # A search-window border is not a game wall. Reacquire in
                # the broad scan if the crop cuts into the contour.
                continue
            left_clip = absolute_x == 0
            right_clip = absolute_x + bw == w
            top_clip = absolute_y == 0
            edge_clip = expected is not None and (left_clip or right_clip or top_clip)
            if area > max_area or area < min_area * (0.40 if edge_clip else 1.0):
                continue
            if not ((0.40 * min_side if top_clip and edge_clip else min_side) <= bh <= max_side
                    and bw <= max_side):
                continue
            if not edge_clip and (bw < min_side or not (0.5 <= bw / bh <= 2.0)):
                continue
            moments = cv2.moments(contour)
            if moments["m00"] == 0.0:
                continue
            cx = moments["m10"] / moments["m00"] + x0
            cy = moments["m01"] / moments["m00"] + y0
            if edge_clip and (left_clip or right_clip) and bw < diameter:
                cx = absolute_x + (bw - diameter / 2 if left_clip else diameter / 2)
            if edge_clip and top_clip and bh < diameter:
                cy = bh - diameter / 2
            candidates.append((cx, cy, area, absolute_x, absolute_y, bw, bh))

        if not candidates:
            return None

        chosen = None
        if expected is not None:
            px, py = expected
            max_distance = 110.0 * logical_scale
            best_distance = float("inf")
            for candidate in candidates:
                distance = math.hypot(candidate[0] - px, candidate[1] - py)
                if distance < best_distance:
                    best_distance = distance
                    chosen = candidate
            if chosen is not None and best_distance > max_distance:
                chosen = None
        if chosen is None:
            chosen = max(candidates, key=lambda c: c[2])

        cx, cy, _area, x, y, bw, bh = chosen
        return (cx, cy), (x, y, bw, bh)
