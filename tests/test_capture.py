"""Capture layer tests that do not start real recorder processes."""

from __future__ import annotations

import time
import unittest

import numpy as np

from capture import WfRecorderCapture


class RawFrameTests(unittest.TestCase):
    def test_bgra_raw_frame_becomes_bgr(self) -> None:
        capture = WfRecorderCapture(
            region={"x": 0, "y": 0, "width": 2, "height": 2}, fps=60
        )
        # Two pixels: pure blue then pure red, in BGRA byte order.
        raw = bytes(
            [
                255,
                0,
                0,
                255,
                0,
                0,
                255,
                255,
                255,
                0,
                0,
                255,
                0,
                0,
                255,
                255,
            ]
        )
        capture._handle_raw(raw, 2, 2)
        frame = capture.latest_frame()
        assert frame is not None
        self.assertEqual(frame.width, 2)
        self.assertEqual(frame.height, 2)
        # BGRA -> BGR: first pixel blue, second red.
        np.testing.assert_array_equal(frame.image[0, 0], [255, 0, 0])
        np.testing.assert_array_equal(frame.image[0, 1], [0, 0, 255])

    def test_wait_for_frame_returns_new_sequence(self) -> None:
        capture = WfRecorderCapture(
            region={"x": 0, "y": 0, "width": 1, "height": 1}, fps=60
        )
        capture._publish(np.zeros((1, 1, 3), dtype=np.uint8))
        first = capture.latest_frame()
        assert first is not None
        self.assertIsNone(capture.wait_for_frame(first.seq, timeout=0.01))
        capture._publish(np.ones((1, 1, 3), dtype=np.uint8))
        second = capture.wait_for_frame(first.seq, timeout=0.2)
        assert second is not None
        self.assertGreater(second.seq, first.seq)

    def test_frame_assembler_math(self) -> None:
        width, height = 384, 718
        frame_bytes = width * height * 4
        self.assertEqual(frame_bytes, 1_102_848)
        # 60 FPS BGRA at this size is about 66 MB/s.
        self.assertGreater(frame_bytes * 60, 60_000_000)

    def test_stats_reports_latest_frame(self) -> None:
        capture = WfRecorderCapture(
            region={"x": 0, "y": 0, "width": 2, "height": 2}, fps=60
        )
        capture._publish(np.zeros((2, 2, 3), dtype=np.uint8))
        stats = capture.stats()
        self.assertEqual(stats["frames"], 1)
        self.assertEqual(stats["backend"], "wf-recorder")
        self.assertGreaterEqual(stats["age_ms"], 0.0)
        time.sleep(0.001)


if __name__ == "__main__":
    unittest.main()
