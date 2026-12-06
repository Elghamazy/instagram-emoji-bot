"""Vision tests using real frames captured from the game."""

from __future__ import annotations

import pathlib
import unittest

import cv2
import numpy as np

from vision import GameState, GameVision, VisionConfig

DATA = pathlib.Path(__file__).parent / "data"


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vision = GameVision(VisionConfig())

    def load(self, name: str) -> np.ndarray:
        path = DATA / name
        image = cv2.imread(str(path))
        if image is None:
            self.fail(f"missing test fixture: {path}")
        return image

    def test_playing_frame(self) -> None:
        frame = self.load("playing_50.png")
        result = self.vision.analyze(frame)
        self.assertEqual(result.state, GameState.PLAYING)
        self.assertTrue(result.paddle_present)
        self.assertIsNotNone(result.ball)
        assert result.ball is not None
        # Ground truth measured from the original 60 FPS clip.
        self.assertAlmostEqual(result.ball[0], 509.0, delta=12.0)
        self.assertAlmostEqual(result.ball[1], 187.0, delta=12.0)
        self.assertIsNotNone(result.paddle_x)
        assert result.paddle_x is not None
        self.assertAlmostEqual(result.paddle_x, 565.0, delta=25.0)
        self.assertGreater(result.yellow_fraction, 0.8)

    def test_low_ball_frames(self) -> None:
        for name in ("playing_90.png", "playing_100.png", "playing_115.png"):
            frame = self.load(name)
            result = self.vision.analyze(frame)
            self.assertEqual(result.state, GameState.PLAYING, name)
            self.assertIsNotNone(result.ball, name)
            assert result.ball is not None
            self.assertGreater(result.ball[1], 700.0, name)

    def test_game_over_burst_is_not_playing(self) -> None:
        frame = self.load("gameover_burst.png")
        result = self.vision.analyze(frame)
        self.assertEqual(result.state, GameState.GAME_OVER_BURST)
        self.assertFalse(result.paddle_present)
        self.assertTrue(result.game_over_text)
        self.assertGreater(result.yellow_fraction, 0.5)

    def test_game_over_screen(self) -> None:
        frame = self.load("gameover_screen.png")
        result = self.vision.analyze(frame)
        self.assertEqual(result.state, GameState.GAME_OVER_SCREEN)
        self.assertGreater(result.purple_fraction, 0.5)
        self.assertLess(result.yellow_fraction, 0.1)

    def test_white_chat_is_other(self) -> None:
        frame = np.full((718, 384, 3), 255, dtype=np.uint8)
        result = self.vision.analyze(frame)
        self.assertEqual(result.state, GameState.OTHER)
        self.assertIsNone(result.ball)

    def test_fresh_round_without_paddle_is_playing(self) -> None:
        # A new round is yellow but the paddle appears only after the first
        # touch.  It must not be mistaken for the game-over burst.
        frame = np.full((718, 384, 3), (0, 215, 245), dtype=np.uint8)
        result = self.vision.analyze(frame)
        self.assertEqual(result.state, GameState.PLAYING)
        self.assertFalse(result.paddle_present)
        self.assertFalse(result.game_over_text)

    def test_golden_field_transition_is_still_playing(self) -> None:
        # The live field occasionally shifts to this golden tone; it is still
        # the playfield, not Instagram UI.
        frame = np.full((718, 384, 3), (90, 179, 255), dtype=np.uint8)
        result = self.vision.analyze(frame)
        self.assertEqual(result.state, GameState.PLAYING)
        self.assertGreater(result.yellow_fraction, 0.9)

    def test_later_fields_keep_tracking(self) -> None:
        for color in ((186, 177, 253), (254, 175, 249), (255, 137, 246)):
            with self.subTest(color=color):
                frame = self.load("playing_50.png")
                yellow = cv2.inRange(frame, (0, 151, 201), (184, 255, 255))
                frame[yellow != 0] = color
                result = self.vision.analyze(frame)
                self.assertEqual(result.state, GameState.PLAYING)
                self.assertTrue(result.paddle_present)
                self.assertIsNotNone(result.ball)

    def test_neutral_palette_preserves_an_active_round(self) -> None:
        frame = self.load("playing_50.png")
        yellow = cv2.inRange(frame, (0, 151, 201), (184, 255, 255))
        frame[yellow != 0] = (207, 187, 206)
        result = self.vision.analyze(frame, expected_ball=(509.0, 187.0))
        self.assertEqual(result.state, GameState.PLAYING)
        self.assertTrue(result.paddle_present)
        self.assertIsNotNone(result.ball)

    def test_previous_position_gate(self) -> None:
        frame = self.load("playing_50.png")
        far_away = (50.0, 1200.0)
        result = self.vision.analyze(frame, previous_ball=far_away)
        # The only real ball is outside the gate, so the detector falls back
        # to the largest plausible component rather than returning nothing.
        self.assertIsNotNone(result.ball)

    def test_predicted_roi_reports_full_frame_coordinates(self) -> None:
        frame = self.load("playing_50.png")
        result = self.vision.analyze(frame, expected_ball=(509.0, 187.0))
        assert result.ball is not None
        self.assertAlmostEqual(result.ball[0], 509.0, delta=12.0)
        self.assertAlmostEqual(result.ball[1], 187.0, delta=12.0)

    def test_predicted_roi_recovers_heart_partly_beyond_wall(self) -> None:
        frame = np.full((718, 384, 3), (153, 243, 253), dtype=np.uint8)
        cv2.circle(frame, (-4, 300), 11, (186, 65, 168), -1)
        result = self.vision.analyze(frame, expected_ball=(-7.5, 561.0))
        assert result.ball is not None
        self.assertLess(result.ball[0], 0)
        self.assertAlmostEqual(result.ball[1], 561.0, delta=4.0)


if __name__ == "__main__":
    unittest.main()
