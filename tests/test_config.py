"""Configuration and project-layout sanity checks."""

from __future__ import annotations

import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with (ROOT / "config.json").open(encoding="utf-8") as handle:
            cls.config = json.load(handle)

    def test_required_sections(self) -> None:
        for section in ("capture", "game", "physics", "input", "control", "debug"):
            self.assertIn(section, self.config)

    def test_logical_resolution(self) -> None:
        game = self.config["game"]
        self.assertEqual(game["logical_width"], 718)
        self.assertEqual(game["logical_height"], 1342)
        self.assertLess(game["playfield"]["left"], game["playfield"]["right"])
        self.assertLess(game["paddle"]["min_center_x"], game["paddle"]["max_center_x"])
        self.assertLess(game["playfield"]["top"], game["paddle"]["collision_y"])

    def test_touch_mapping_regression(self) -> None:
        touch = self.config["input"]
        self.assertAlmostEqual(touch["touch_offset_x"], 140.0)
        self.assertAlmostEqual(touch["touch_offset_y"], 0.0)
        self.assertAlmostEqual(touch["touch_scale_x"], 384.0 / 718.0, places=4)
        self.assertAlmostEqual(touch["touch_scale_y"], 718.0 / 1342.0, places=4)

    def test_safe_defaults(self) -> None:
        self.assertFalse(self.config["control"]["start_armed"])
        self.assertFalse(self.config["control"]["auto_restart"])
        self.assertEqual(self.config["capture"]["fps"], 60)

    def test_required_files_exist(self) -> None:
        required = [
            "main.py",
            "capture.py",
            "vision.py",
            "physics.py",
            "controller.py",
            "calibration.py",
            "debug.py",
            "input_helper.py",
            "hotkeys.py",
            "config.json",
            "requirements.txt",
            "setup.sh",
            "README.md",
        ]
        missing = [name for name in required if not (ROOT / name).exists()]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
