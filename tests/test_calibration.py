"""Geometry and coordinate-mapping tests."""

from __future__ import annotations

import unittest

from calibration import apply_saved_calibration, strip_geometry, strip_matches_expected
from main import parse_region


class StripGeometryTests(unittest.TestCase):
    def test_saved_measurements_keep_configured_walls(self) -> None:
        config = {"game": {"playfield": {"top": 24}, "paddle": {"width": 113}}}
        saved = {"game": {"playfield": {"top": 157}, "paddle": {"width": 112}}}
        apply_saved_calibration(config, saved)
        self.assertEqual(config["game"], {"playfield": {"top": 24}, "paddle": {"width": 112}})

    def test_waydroid_window_maps_to_measured_region(self) -> None:
        window = {"x": 690, "y": 38, "width": 664, "height": 718}
        geometry = strip_geometry(window, 718, 1342)
        assert geometry is not None
        region = geometry["region"]
        self.assertEqual(region["x"], 830)
        self.assertEqual(region["y"], 38)
        self.assertEqual(region["width"], 384)
        self.assertEqual(region["height"], 718)
        touch = geometry["touch"]
        self.assertAlmostEqual(touch["offset_x"], 140.0)
        self.assertAlmostEqual(touch["offset_y"], 0.0)
        self.assertAlmostEqual(touch["scale_x"], 384.0 / 718.0, places=5)
        self.assertAlmostEqual(touch["scale_y"], 718.0 / 1342.0, places=5)

    def test_invalid_window(self) -> None:
        self.assertIsNone(
            strip_geometry({"x": 0, "y": 0, "width": 0, "height": 0}, 718, 1342)
        )

    def test_colour_strip_must_match_expected_exactly(self) -> None:
        expected = {"x": 140, "y": 0, "width": 384, "height": 718}
        self.assertTrue(
            strip_matches_expected(
                {"x": 140, "y": 0, "width": 384, "height": 718}, expected
            )
        )
        self.assertTrue(
            strip_matches_expected(
                {"x": 142, "y": 2, "width": 382, "height": 716}, expected
            )
        )
        # Pink screen cropped above Android's bottom navigation bar: the old
        # 8% aspect check accepted this, and it broke the touch Y mapping.
        self.assertFalse(
            strip_matches_expected(
                {"x": 140, "y": 0, "width": 384, "height": 667}, expected
            )
        )
        self.assertFalse(
            strip_matches_expected(
                {"x": 120, "y": 0, "width": 384, "height": 718}, expected
            )
        )


class RegionArgumentTests(unittest.TestCase):
    def test_parse_region(self) -> None:
        self.assertEqual(
            parse_region("830,38 384x718"),
            {"x": 830, "y": 38, "width": 384, "height": 718},
        )

    def test_parse_region_rejects_bad_input(self) -> None:
        for value in ("830,38", "830,38 0x718", "-1,38 384x718", "a,b cx d"):
            with self.assertRaises(SystemExit, msg=value):
                parse_region(value)


if __name__ == "__main__":
    unittest.main()
