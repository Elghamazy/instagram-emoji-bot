"""Debug overlay rendering tests (no ffplay process is started)."""

from __future__ import annotations

import unittest

import numpy as np

from controller import ControlStatus
from debug import annotate
from physics import BallPredictor, PlayfieldGeometry
from vision import Detection, GameState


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


class OverlayTests(unittest.TestCase):
    def test_annotate_preserves_shape_and_does_not_mutate(self) -> None:
        frame = np.full((718, 384, 3), 40, dtype=np.uint8)
        original = frame.copy()
        detection = Detection(
            state=GameState.PLAYING,
            frame_width=384,
            frame_height=718,
            ball=(300.0, 500.0),
            ball_capture=(160.0, 267.0),
            ball_bbox=(150, 258, 20, 20),
            paddle_x=300.0,
            paddle_bbox=(140, 665, 60, 24),
            paddle_present=True,
        )
        predictor = BallPredictor(geometry())
        for index in range(8):
            predictor.update(200 + index * 15, 400 + index * 30, 100.0 + index / 60.0)
        control = ControlStatus(
            backend="fake",
            armed=True,
            down=True,
            target=300.0,
            raw=(300, 630),
            sends=4,
            last_send_age_ms=12.0,
        )
        info = {
            "fps": 60.0,
            "capture_age_ms": 3.0,
            "logical_width": 718,
            "logical_height": 1342,
        }
        output = annotate(frame, detection, predictor, control, info)
        self.assertEqual(output.shape, frame.shape)
        np.testing.assert_array_equal(frame, original)
        self.assertFalse(np.array_equal(output, frame))

    def test_annotate_handles_empty_inputs(self) -> None:
        frame = np.zeros((10, 6, 3), dtype=np.uint8)
        output = annotate(frame)
        self.assertEqual(output.shape, frame.shape)


if __name__ == "__main__":
    unittest.main()
