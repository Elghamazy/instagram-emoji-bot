"""Controller tests using a fake input backend (no real injection)."""

from __future__ import annotations

import json
import pathlib
import unittest

from controller import NullBackend, PaddleController
from physics import Intercept
from vision import Detection, GameState

ROOT = pathlib.Path(__file__).resolve().parent.parent


def base_config() -> dict:
    with (ROOT / "config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    config["input"]["tap_ms"] = 1
    config["control"]["heartbeat_ms"] = 250
    return config


class FakeBackend:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.down_state = False

    def connect(self) -> None:
        pass

    def down(self, x: int, y: int) -> None:
        self.calls.append(("down", x, y))
        self.down_state = True

    def move(self, x: int, y: int) -> None:
        self.calls.append(("move", x, y))

    def up(self) -> None:
        self.calls.append(("up",))
        self.down_state = False

    def close(self) -> None:
        pass


class FakePredictor:
    def __init__(self, x: float, t: float, ready: bool = True, vy: float = 600.0) -> None:
        self._intercept = Intercept(x=x, t=t, speed=900.0)
        self.ready = ready
        self.vy = vy
        self.vx = 0.0
        self.samples = 8

    def intercept(self):
        return self._intercept

    def update(self, *_args) -> bool:
        return True

    def reset(self) -> None:
        pass


def detection(state: GameState = GameState.PLAYING, ball=(300.0, 700.0), paddle=300.0):
    return Detection(
        state=state,
        frame_width=384,
        frame_height=718,
        ball=ball,
        paddle_x=paddle,
        paddle_present=True,
    )


def touch() -> dict:
    return {
        "offset_x": 140.0,
        "offset_y": 0.0,
        "scale_x": 384.0 / 718.0,
        "scale_y": 718.0 / 1342.0,
    }


class MappingTests(unittest.TestCase):
    def test_logical_to_raw_matches_measured_mapping(self) -> None:
        backend = FakeBackend()
        controller = PaddleController(base_config(), touch(), None, backend=backend)
        raw_x, raw_y = controller.logical_to_raw(359.0, 1180.0)
        self.assertAlmostEqual(raw_x, 140.0 + 359.0 * 384.0 / 718.0, delta=1.0)
        self.assertAlmostEqual(raw_y, 1180.0 * 718.0 / 1342.0, delta=1.0)

    def test_clamps_to_paddle_range(self) -> None:
        controller = PaddleController(
            base_config(), touch(), None, backend=FakeBackend()
        )
        low = controller.geometry.clamp_paddle(-500)
        high = controller.geometry.clamp_paddle(5000)
        self.assertEqual(low, 58.0)
        self.assertEqual(high, 660.0)


class ControlTests(unittest.TestCase):
    def build(self):
        backend = FakeBackend()
        controller = PaddleController(
            base_config(), touch(), None, backend=backend
        )
        return controller, backend

    def test_observation_never_touches(self) -> None:
        controller, backend = self.build()
        controller.update(detection(), FakePredictor(300, 0.5), now=1000.0)
        self.assertEqual(backend.calls, [])
        self.assertFalse(controller.status(1000.0).down)

    def test_first_armed_frame_places_at_intercept(self) -> None:
        controller, backend = self.build()
        controller.arm()
        controller.update(detection(), FakePredictor(200, 0.5), now=1000.0)
        self.assertEqual(backend.calls[0][0], "down")
        expected_x = int(round(140.0 + 200.0 * 384.0 / 718.0))
        self.assertAlmostEqual(backend.calls[0][1], expected_x, delta=1)
        self.assertTrue(controller.status(1000.0).down)

    def test_moves_toward_new_intercept_but_respects_deadband(self) -> None:
        controller, backend = self.build()
        controller.arm()
        controller.update(detection(), FakePredictor(200, 0.5), now=1000.0)
        moves_before = len([c for c in backend.calls if c[0] == "move"])
        controller.update(detection(), FakePredictor(202, 0.5), now=1000.02)
        moves_after = len([c for c in backend.calls if c[0] == "move"])
        self.assertEqual(moves_before, moves_after)
        controller.update(detection(), FakePredictor(300, 0.5), now=1000.04)
        self.assertEqual(backend.calls[-1][0], "move")
        self.assertAlmostEqual(
            backend.calls[-1][1], int(round(140.0 + 300.0 * 384.0 / 718.0)), delta=1
        )

    def test_commit_window_freezes_target(self) -> None:
        controller, backend = self.build()
        controller.arm()
        controller.update(detection(), FakePredictor(200, 0.5), now=1000.0)
        controller.update(detection(), FakePredictor(600, 0.05), now=1000.02)
        self.assertFalse(any(c[0] == "move" for c in backend.calls))

    def test_fast_ball_can_correct_a_large_miss_later(self) -> None:
        controller, backend = self.build()
        controller.arm()
        predictor = FakePredictor(200, 0.5)
        controller.update(detection(), predictor, now=1000.0)
        predictor._intercept = Intercept(x=500, t=0.075, speed=5500)
        controller.update(detection(), predictor, now=1000.02)
        self.assertEqual(backend.calls[-1][0], "move")
        self.assertEqual(controller.status(1000.02).target, 500)

    def test_heartbeat_resends_while_holding(self) -> None:
        controller, backend = self.build()
        controller.arm()
        controller.update(detection(), FakePredictor(200, 0.5), now=1000.0)
        controller.update(detection(), FakePredictor(200, 0.5), now=1000.30)
        self.assertEqual(backend.calls[-1][0], "move")

    def test_reasserts_aim_when_paddle_has_not_arrived(self) -> None:
        controller, backend = self.build()
        controller.arm()
        predictor = FakePredictor(120, 0.5)
        controller.update(detection(paddle=300), predictor, now=1000.0)
        controller.update(detection(paddle=300), predictor, now=1000.04)
        self.assertEqual(backend.calls[-1][0], "move")
        self.assertEqual(backend.calls[-1][1:], backend.calls[0][1:])

        controller.update(detection(paddle=120), predictor, now=1000.08)
        self.assertEqual(len(backend.calls), 2)

    def test_game_over_releases_immediately(self) -> None:
        controller, backend = self.build()
        controller.arm()
        controller.update(detection(), FakePredictor(200, 0.5), now=1000.0)
        controller.update(
            detection(state=GameState.GAME_OVER_SCREEN),
            FakePredictor(200, 0.5),
            now=1000.02,
        )
        self.assertEqual(backend.calls[-1], ("up",))
        self.assertFalse(controller.status(1000.02).down)

    def test_disarm_releases(self) -> None:
        controller, backend = self.build()
        controller.arm()
        controller.update(detection(), FakePredictor(200, 0.5), now=1000.0)
        controller.disarm()
        self.assertEqual(backend.calls[-1], ("up",))

    def test_null_backend_never_injects(self) -> None:
        controller = PaddleController(
            base_config(), touch(), None, backend=NullBackend()
        )
        controller.arm()
        controller.update(detection(), FakePredictor(200, 0.5), now=1000.0)
        self.assertTrue(controller.armed)  # arming is allowed, injection is not
        self.assertEqual(controller.backend.name, "null")

    def test_tap_uses_play_again_coordinates(self) -> None:
        controller, backend = self.build()
        controller.tap_logical(359.0, 1237.0)
        down = [c for c in backend.calls if c[0] == "down"][0]
        self.assertAlmostEqual(down[1], 140.0 + 359.0 * 384.0 / 718.0, delta=1.0)
        self.assertAlmostEqual(down[2], 1237.0 * 718.0 / 1342.0, delta=1.0)
        self.assertEqual(backend.calls[-1], ("up",))


if __name__ == "__main__":
    unittest.main()
