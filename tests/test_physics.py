"""Unit tests for the deterministic ball predictor."""

from __future__ import annotations

import math
import unittest

from physics import BallPredictor, PlayfieldGeometry, reflect_coordinate


def geometry() -> PlayfieldGeometry:
    return PlayfieldGeometry(
        left=13.0,
        right=705.0,
        top=157.0,
        collision_y=1225.0,
        paddle_min_x=58.0,
        paddle_max_x=660.0,
        ball_radius=18.0,
    )


class ReflectTests(unittest.TestCase):
    def test_inside_is_unchanged(self) -> None:
        self.assertAlmostEqual(reflect_coordinate(300, 13, 705), 300)

    def test_reflects_off_right(self) -> None:
        # 717 is 12 px past the right wall at 705.
        self.assertAlmostEqual(reflect_coordinate(717, 13, 705), 693)

    def test_reflects_off_left(self) -> None:
        self.assertAlmostEqual(reflect_coordinate(1, 13, 705), 25)

    def test_many_reflections(self) -> None:
        value = reflect_coordinate(13 + 4 * (705 - 13), 13, 705)
        self.assertAlmostEqual(value, 13)


class PredictorTests(unittest.TestCase):
    def feed_straight(
        self,
        predictor: BallPredictor,
        x0: float,
        y0: float,
        vx: float,
        vy: float,
        frames: int = 10,
        dt: float = 1.0 / 60.0,
    ) -> float:
        t = 1000.0
        for _ in range(frames):
            predictor.update(x0 + vx * (t - 1000.0), y0 + vy * (t - 1000.0), t)
            t += dt
        return t

    def test_velocity_and_intercept(self) -> None:
        predictor = BallPredictor(geometry())
        t = self.feed_straight(predictor, 300, 700, 200, 600)
        self.assertAlmostEqual(predictor.vx, 200, delta=0.5)
        self.assertAlmostEqual(predictor.vy, 600, delta=0.5)

        last_t = predictor.last_t
        intercept = predictor.intercept()
        self.assertIsNotNone(intercept)
        assert intercept is not None
        # The y coordinate at the last observation is based on 10 samples.
        last = predictor._obs[-1]  # type: ignore[attr-defined]
        expected_t = (1225.0 - last.y) / 600.0
        self.assertAlmostEqual(intercept.t, expected_t, delta=0.002)
        expected_x = last.x + 200.0 * expected_t
        self.assertAlmostEqual(intercept.x, expected_x, delta=0.5)
        self.assertGreater(last_t, t - 1.0)

    def test_right_wall_reflection(self) -> None:
        predictor = BallPredictor(geometry())
        self.feed_straight(predictor, 620, 600, 500, 500, frames=12)
        intercept = predictor.intercept()
        self.assertIsNotNone(intercept)
        assert intercept is not None
        last = predictor._obs[-1]  # type: ignore[attr-defined]
        expected_t = (1225.0 - last.y) / 500.0
        expected_x = reflect_coordinate(last.x + 500.0 * expected_t, 13, 705)
        self.assertAlmostEqual(intercept.x, expected_x, delta=1.0)

    def test_top_wall_bounce_included(self) -> None:
        predictor = BallPredictor(geometry())
        self.feed_straight(predictor, 300, 200, 100, -600, frames=3)
        intercept = predictor.intercept()
        self.assertIsNotNone(intercept)
        assert intercept is not None
        last = predictor._obs[-1]  # type: ignore[attr-defined]
        expected_t = (last.y - 157.0) / 600.0 + (1225.0 - 157.0) / 600.0
        self.assertAlmostEqual(intercept.t, expected_t, delta=0.01)

    def test_bounce_resets_regression(self) -> None:
        predictor = BallPredictor(geometry())
        # Move left into the wall, then bounce right.
        predictor.update(100, 500, 0.0)
        predictor.update(80, 500, 1 / 60)
        predictor.update(60, 500, 2 / 60)
        predictor.update(40, 500, 3 / 60)
        predictor.update(60, 500, 4 / 60)
        predictor.update(80, 500, 5 / 60)
        self.assertAlmostEqual(predictor.vx, 1200, delta=5.0)
        self.assertGreater(predictor.vx, 0)

    def test_skipped_wall_frame_does_not_look_like_a_horizontal_slowdown(self) -> None:
        predictor = BallPredictor(geometry())
        predictor.update(132, 661, 0.0)
        predictor.update(84, 709, 1 / 60)
        predictor.update(36, 757, 2 / 60)
        predictor.update(37, 853, 4 / 60)

        intercept = predictor.intercept()
        assert intercept is not None
        self.assertAlmostEqual(predictor.vx, 2880)
        self.assertAlmostEqual(intercept.x, 409)

        predictor.update(86, 901, 5 / 60)
        self.assertAlmostEqual(predictor.vx, 2940)

    def test_game_tick_model_anticipates_an_overshooting_bounce(self) -> None:
        predictor = BallPredictor(geometry(), game_tick_hz=60.0)
        for tick in range(9):
            predictor.update(289 + tick * 48, 231 + tick * 62, tick / 60)

        before_bounce = predictor.intercept()
        assert before_bounce is not None
        self.assertAlmostEqual(before_bounce.x, 384, delta=12)

        # The ball was outside the capture on tick 9 and came back into view
        # at almost the same x. The small positive dx hides the reversal.
        predictor.update(675, 851, 10 / 60)
        after_bounce = predictor.intercept()
        assert after_bounce is not None
        self.assertLess(predictor.vx, 0)
        self.assertAlmostEqual(after_bounce.x, before_bounce.x, delta=5)

    def test_duplicate_frames_are_ignored(self) -> None:
        predictor = BallPredictor(geometry())
        predictor.update(100, 500, 0.0)
        predictor.update(120, 500, 1 / 60)
        before = predictor.speed
        accepted = predictor.update(120.1, 500.05, 2 / 60)
        self.assertFalse(accepted)
        self.assertAlmostEqual(predictor.speed, before, delta=1.0)

    def test_not_ready_without_enough_samples(self) -> None:
        predictor = BallPredictor(geometry())
        self.assertIsNone(predictor.intercept())
        predictor.update(100, 500, 0.0)
        self.assertIsNone(predictor.intercept())

    def test_paddle_clamping(self) -> None:
        geom = geometry()
        self.assertEqual(geom.clamp_paddle(0), 58.0)
        self.assertEqual(geom.clamp_paddle(1000), 660.0)
        self.assertEqual(geom.clamp_paddle(300), 300.0)

    def test_speed_is_finite(self) -> None:
        predictor = BallPredictor(geometry())
        self.feed_straight(predictor, 300, 700, 0, -1000, frames=5)
        speed = predictor.speed
        self.assertTrue(math.isfinite(speed))
        self.assertGreater(speed, 900)


if __name__ == "__main__":
    unittest.main()
