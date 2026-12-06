"""Deterministic ball physics and interception prediction.

The Instagram emoji game uses very simple ball physics: the heart travels in a
straight line at constant speed, reflecting off the left, right and top walls.
There is no gravity and no acceleration.  This module estimates the velocity of
the ball from noisy frame observations and predicts the x coordinate at the
moment the ball reaches the paddle.

All coordinates in this module are *logical game pixels* (718 x 1342).  The
capture layer converts screen pixels into this coordinate space, and the input
layer converts logical pixels back into Waydroid raw touch coordinates.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


@dataclass(frozen=True)
class PlayfieldGeometry:
    """Static geometry of the playfield, in logical game pixels."""

    left: float
    right: float
    top: float
    collision_y: float
    paddle_min_x: float
    paddle_max_x: float
    ball_radius: float = 18.0

    @classmethod
    def from_config(cls, config: dict) -> "PlayfieldGeometry":
        game = config["game"]
        field = game["playfield"]
        paddle = game["paddle"]
        ball = game["ball"]
        return cls(
            left=float(field["left"]),
            right=float(field["right"]),
            top=float(field["top"]),
            collision_y=float(paddle["collision_y"]),
            paddle_min_x=float(paddle["min_center_x"]),
            paddle_max_x=float(paddle["max_center_x"]),
            ball_radius=float(ball["radius"]),
        )

    def clamp_paddle(self, x: float) -> float:
        return min(self.paddle_max_x, max(self.paddle_min_x, x))


@dataclass(frozen=True)
class Observation:
    t: float
    x: float
    y: float


@dataclass(frozen=True)
class Intercept:
    """Predicted impact point on the paddle collision plane."""

    x: float
    t: float
    speed: float = 0.0


def reflect_coordinate(value: float, low: float, high: float) -> float:
    """Reflect ``value`` into ``[low, high]`` as if bouncing between walls."""
    if high <= low:
        return low
    span = high - low
    folded = (value - low) % (2.0 * span)
    if folded > span:
        folded = 2.0 * span - folded
    return low + folded


def _reflect_game_ticks(
    x: float, step: float, ticks: float, left: float, right: float
) -> float:
    """Game walls reverse the next tick without undoing this tick's overshoot."""
    if right <= left:
        return left
    if step == 0:
        return x
    while ticks > 0:
        wall = right if step > 0 else left
        ticks_to_wall = max(0, math.ceil((wall - x) / step))
        if ticks <= ticks_to_wall:
            return x + step * ticks
        x += step * ticks_to_wall
        ticks -= ticks_to_wall
        step = -step
    return x


class BallPredictor:
    """Track the ball and predict where it crosses the paddle plane.

    The predictor is fed one observation per captured frame.  Observations may
    be duplicated (the capture pipeline can repeat a frame) or missing (a
    dropped frame); both are handled.  A sign change in either axis is treated
    as a wall bounce, which resets the regression window so that the outgoing
    velocity is not averaged with the incoming one.
    """

    def __init__(
        self,
        geometry: PlayfieldGeometry,
        velocity_window: int = 7,
        min_speed_px_s: float = 100.0,
        max_prediction_s: float = 5.0,
        game_tick_hz: Optional[float] = None,
    ) -> None:
        self.geometry = geometry
        self.velocity_window = max(3, int(velocity_window))
        self.min_speed_px_s = float(min_speed_px_s)
        self.max_prediction_s = float(max_prediction_s)
        self.game_tick_hz = game_tick_hz
        self._obs: Deque[Observation] = deque(maxlen=self.velocity_window)
        self._angles: deque[float] = deque(maxlen=21)
        self._vertical_steps: deque[float] = deque(maxlen=7)
        self._left_turns: deque[tuple[float, float]] = deque(maxlen=18)
        self._right_turns: deque[tuple[float, float]] = deque(maxlen=18)
        self.vx = 0.0
        self.vy = 0.0
        self.last_t: Optional[float] = None

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._obs.clear()
        self._angles.clear()
        self._vertical_steps.clear()
        self._left_turns.clear()
        self._right_turns.clear()
        self.vx = 0.0
        self.vy = 0.0
        self.last_t = None

    @property
    def samples(self) -> int:
        return len(self._obs)

    @property
    def position(self) -> Optional[tuple[float, float]]:
        if not self._obs:
            return None
        last = self._obs[-1]
        return last.x, last.y

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def ready(self) -> bool:
        return bool(self._obs) and self.speed >= self.min_speed_px_s

    def staleness(self, now: float) -> float:
        if self.last_t is None:
            return float("inf")
        return max(0.0, now - self.last_t)

    # --------------------------------------------------------------- updating
    def update(self, x: float, y: float, t: float) -> bool:
        """Add an observation.  Returns True when it was useful.

        Duplicate frames (same position within a sub-pixel tolerance) are
        ignored. A velocity sign flip starts a new regression window. At a
        side wall, keep the reflected velocity until two samples are available
        on the outgoing path.
        """
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(t)):
            return False
        if self._obs and t <= self._obs[-1].t + 1e-6:
            return False

        observation = Observation(t=t, x=x, y=y)
        if self._obs:
            prev = self._obs[-1]
            dx = x - prev.x
            dy = y - prev.y
            dt = t - prev.t
            if abs(dx) < 0.35 and abs(dy) < 0.35 and dt < 0.1:
                # Capture repeated the same frame.  Do not let a zero delta
                # destroy the velocity estimate.
                return False

            if self.ready and dt > 0.0:
                flipped_x = self.vx * dx < 0.0 and abs(dx) > 0.75
                flipped_y = self.vy * dy < 0.0 and abs(dy) > 0.75
                if not flipped_y:
                    wall = self.geometry.left if self.vx < 0 else self.geometry.right
                    distance = abs(prev.x - wall)
                    explicit_turn = flipped_x and (
                        distance <= abs(self.vx) * dt + self.geometry.ball_radius
                    )
                    if explicit_turn or self._missed_wall_turn(distance, dx, dy):
                        # Samples straddling the bounce can be nearly aligned
                        # in x. Their delta is not the outgoing velocity.
                        self._learn_wall_turn(prev, observation)
                        self._obs.clear()
                        self._obs.append(observation)
                        self.vx = -self.vx
                        self.last_t = t
                        return True
                if flipped_x or flipped_y:
                    # Start a new straight segment at the bounce.
                    self._obs.clear()
                    self._obs.append(prev)

            self._learn_game_motion(prev, observation)

        self._obs.append(observation)
        self.last_t = t
        self._fit()
        return True

    def _missed_wall_turn(self, distance: float, dx: float, dy: float) -> bool:
        if len(self._angles) < 5 or abs(dy) < 10 or abs(self.vx) < self.min_speed_px_s:
            return False
        travel = statistics.median(self._angles) * abs(dy)
        return distance < travel and abs(dx) < travel * 0.6

    def _learn_game_motion(self, previous: Observation, current: Observation) -> None:
        if self.game_tick_hz is None:
            return
        ticks = round((current.t - previous.t) * self.game_tick_hz)
        dy = abs(current.y - previous.y)
        # Pairs close to the top or paddle can include a vertical bounce.
        top = self.geometry.top + 50
        bottom = self.geometry.collision_y - 60
        if not (1 <= ticks <= 4 and dy >= 5 and top < min(previous.y, current.y)
                and max(previous.y, current.y) < bottom):
            return
        if len(self._vertical_steps) >= 3:
            estimated_step = statistics.median(self._vertical_steps)
            # A skipped render or a pair straddling a wall is not a speed
            # change. Keep the previous estimate until ordinary pairs return.
            if not (0.70 * estimated_step <= dy / ticks <= 1.38 * estimated_step):
                return
        self._vertical_steps.append(dy / ticks)
        left = self.geometry.left + 30
        right = self.geometry.right - 30
        if left < min(previous.x, current.x) and max(previous.x, current.x) < right:
            ratio = abs(current.x - previous.x) / dy
            if 0.2 <= ratio <= 3.0:
                self._angles.append(ratio)

    def _learn_wall_turn(self, previous: Observation, current: Observation) -> None:
        if len(self._angles) < 5 or len(self._vertical_steps) < 3:
            return
        if min(previous.y, current.y) <= self.geometry.top + 70 or (
            max(previous.y, current.y) >= self.geometry.collision_y - 70
        ):
            return
        ratio = statistics.median(self._angles)
        stride = statistics.median(self._vertical_steps) * ratio
        if self.vx < 0:
            distances = previous.x + current.x - 2 * self.geometry.left
            turns = self._left_turns
        else:
            distances = 2 * self.geometry.right - previous.x - current.x
            turns = self._right_turns
        travel = abs(current.y - previous.y) * ratio
        crossing = (distances - travel) / 2
        if -stride - 8.0 <= crossing <= 20.0 and travel > 5.0:
            # On the tick before reflection the ball was one stride farther
            # inside. The trigger therefore lies between those two points.
            turns.append((crossing - 2.5, crossing + stride + 2.5))

    @staticmethod
    def _wall_offsets(turns: deque[tuple[float, float]]) -> tuple[float, float, float]:
        low = max((bounds[0] for bounds in turns), default=-1.0)
        high = min((bounds[1] for bounds in turns), default=13.0)
        low = min(16.0, max(-1.0, low))
        high = max(low, min(16.0, high))
        return low, (low + high) / 2, high

    def _fit(self) -> None:
        if len(self._obs) < 2:
            self.vx = 0.0
            self.vy = 0.0
            return

        # Least-squares slope with times relative to the newest sample.  This
        # avoids loss of precision when CLOCK_MONOTONIC is large.
        t_new = self._obs[-1].t
        n = 0
        sum_t = sum_x = sum_y = 0.0
        sum_tt = sum_tx = sum_ty = 0.0
        for obs in self._obs:
            dt = obs.t - t_new
            n += 1
            sum_t += dt
            sum_x += obs.x
            sum_y += obs.y
            sum_tt += dt * dt
            sum_tx += dt * obs.x
            sum_ty += dt * obs.y

        denominator = n * sum_tt - sum_t * sum_t
        if abs(denominator) < 1e-12:
            # Degenerate timestamps; fall back to the last delta.
            p0, p1 = self._obs[-2], self._obs[-1]
            dt = p1.t - p0.t
            if dt <= 0:
                return
            self.vx = (p1.x - p0.x) / dt
            self.vy = (p1.y - p0.y) / dt
        else:
            self.vx = (n * sum_tx - sum_t * sum_x) / denominator
            self.vy = (n * sum_ty - sum_t * sum_y) / denominator

        # Late-game speed legitimately exceeds 6,000 px/s. Keep the
        # multi-sample fit rather than falling back to noisy frame deltas.
        if not math.isfinite(self.speed):
            self.reset()

    # ------------------------------------------------------------- prediction
    def predict_x_at(self, time_ahead_s: float) -> float:
        """Predict the ball's x coordinate ``time_ahead_s`` seconds from now."""
        if not self._obs:
            return 0.0
        last = self._obs[-1]
        return reflect_coordinate(
            last.x + self.vx * float(time_ahead_s),
            self.geometry.left,
            self.geometry.right,
        )

    def time_to_paddle(self) -> Optional[float]:
        """Seconds until the ball reaches the paddle plane.

        If the ball is currently moving upwards, the top-wall reflection is
        included, so the returned time is for the *next* downward crossing.
        """
        if not self._obs or not self.ready:
            return None
        last = self._obs[-1]
        y = last.y
        vy = self.vy
        top = self.geometry.top
        plane = self.geometry.collision_y

        if y >= plane:
            return 0.0
        if abs(vy) < 1e-6:
            return None
        if vy > 0.0:
            t = (plane - y) / vy
        else:
            upward = (y - top) / (-vy)
            if upward < 0.0:
                upward = 0.0
            t = upward + (plane - top) / (-vy)
        if not math.isfinite(t) or t < 0.0 or t > self.max_prediction_s:
            return None
        return t

    def intercept(self) -> Optional[Intercept]:
        """Predict the x coordinate where the ball will meet the paddle."""
        t = self.time_to_paddle()
        if t is None or not self._obs:
            return None
        x = self.predict_x_at(t)
        if t > 0 and abs(self.vx) > self.min_speed_px_s and (
            len(self._angles) >= 5 and len(self._vertical_steps) >= 3
        ):
            x, t = self._game_intercept()
        return Intercept(x=x, t=t, speed=self.speed)

    def _game_intercept(self) -> tuple[float, float]:
        last = self._obs[-1]
        vertical_step = statistics.median(self._vertical_steps)
        horizontal_step = math.copysign(
            vertical_step * statistics.median(self._angles), self.vx
        )
        # Start placing the paddle while the ball is still going up, using
        # the speed measured in this rally rather than the reduced deltas
        # from frames straddling a bounce.
        drop = (self.geometry.collision_y - last.y) / vertical_step
        top = self.geometry.top
        top_ticks = (
            [max(0, math.ceil((last.y - wall) / vertical_step)) for wall in (top-6, top, top+6)]
            if self.vy < 0 else [0]
        )
        wall_offsets = tuple(zip(
            self._wall_offsets(self._left_turns), self._wall_offsets(self._right_turns)
        ))
        # The heart centroid shifts a few pixels as it rotates and clips at
        # the edge. Aim between plausible wall thresholds when that would
        # change which tick reflects the ball.
        predictions = [
            _reflect_game_ticks(
                last.x, horizontal_step, drop + 2 * upward + 8.0 / vertical_step,
                self.geometry.left + left, self.geometry.right - right,
            )
            for upward in top_ticks
            for left, right in wall_offsets
        ]
        low, high = min(predictions), max(predictions)
        x = (low + high) / 2.0
        if high - low > 2 * self.geometry.paddle_min_x:
            # The two possible trajectories are farther apart than the
            # paddle is wide. Choose the central wall estimate instead of
            # aiming between two positions the paddle cannot both cover.
            x = statistics.median(predictions)
        assert self.game_tick_hz is not None
        return self.geometry.clamp_paddle(x), (drop + 2 * top_ticks[len(top_ticks)//2]) / self.game_tick_hz

    def predicted_position(self, time_ahead_s: float) -> Optional[tuple[float, float]]:
        """Approximate future position (used by the debug overlay)."""
        if not self._obs:
            return None
        last = self._obs[-1]
        t = max(0.0, float(time_ahead_s))
        x = reflect_coordinate(
            last.x + self.vx * t, self.geometry.left, self.geometry.right
        )
        # Y motion with top-wall reflection only (the paddle ends the flight).
        span = max(1.0, self.geometry.collision_y - self.geometry.top)
        y_folded = (last.y + self.vy * t - self.geometry.top) % (2.0 * span)
        if y_folded > span:
            y_folded = 2.0 * span - y_folded
        y = self.geometry.top + y_folded
        return x, y

    def tracking_position(self, now: float) -> Optional[tuple[float, float]]:
        """Expected location in the next captured image, for the vision ROI."""
        if self.last_t is None or not self.ready or self.staleness(now) > 0.10:
            return None
        age = self.staleness(now)
        if self.game_tick_hz is None or len(self._angles) < 5 or len(self._vertical_steps) < 3:
            return self.predicted_position(age)
        assert self.position is not None
        x, y = self.position
        ticks = round(age * self.game_tick_hz)
        stride = statistics.median(self._vertical_steps)
        dx = math.copysign(stride * statistics.median(self._angles), self.vx)
        dy = math.copysign(stride, self.vy)
        left, right = self.geometry.left, self.geometry.right
        x = _reflect_game_ticks(
            x, dx, ticks, left + self._wall_offsets(self._left_turns)[1],
            right - self._wall_offsets(self._right_turns)[1],
        )
        y = _reflect_game_ticks(y, dy, ticks, self.geometry.top, self.geometry.collision_y)
        return x, y
