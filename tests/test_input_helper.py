"""Privileged helper tests that never touch a real Waydroid FIFO."""

from __future__ import annotations

import os
import struct
import tempfile
import time
import unittest

import input_helper
from input_helper import TouchInjector


class EventEncodingTests(unittest.TestCase):
    def test_event_is_24_byte_linux_input_event(self) -> None:
        payload = TouchInjector._event(input_helper.EV_ABS, 0x35, 321)
        self.assertEqual(len(payload), 24)
        sec, usec, kind, code, value = struct.unpack("<qqHHi", payload)
        self.assertEqual(kind, input_helper.EV_ABS)
        self.assertEqual(code, 0x35)
        self.assertEqual(value, 321)
        now = time.monotonic()
        self.assertAlmostEqual(sec + usec / 1e6, now, delta=1.0)

    def test_find_system_server_returns_int_or_none(self) -> None:
        pid = input_helper.find_system_server()
        self.assertTrue(pid is None or (isinstance(pid, int) and pid > 0))


class InjectorTests(unittest.TestCase):
    def make_injector(self):
        injector = TouchInjector(watchdog_s=0.6)
        read_fd, write_fd = os.pipe()
        os.set_blocking(read_fd, False)
        injector._fd = write_fd
        injector._pid = 1
        injector._fifo_ready_at = 0.0
        return injector, read_fd, write_fd

    def test_reopens_replaced_fifo_without_pid_change(self) -> None:
        injector = TouchInjector()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "wl_touch_events")
            os.mkfifo(path)
            try:
                injector._refresh_attachment_locked(123, path)
                injector.down(300, 400)
                self.assertTrue(injector.status()["down"])

                os.unlink(path)
                injector._refresh_attachment_locked(123, path)
                self.assertFalse(injector.status()["down"])
                self.assertTrue(os.path.samestat(os.fstat(injector._fd), os.stat(path)))

                os.rename(path, path + ".old")
                os.mkfifo(path)
                injector._refresh_attachment_locked(123, path)
                self.assertTrue(injector.status()["ready"])
                self.assertTrue(os.path.samestat(os.fstat(injector._fd), os.stat(path)))
                reader = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                try:
                    injector.down(320, 420)
                    self.assertEqual(len(os.read(reader, 4096)), 6 * 24)
                finally:
                    os.close(reader)
            finally:
                injector.close()

    def test_down_sequence_and_clamping(self) -> None:
        injector, read_fd, write_fd = self.make_injector()
        try:
            injector.down(9999, -50)
            payload = os.read(read_fd, 4096)
            events = [
                struct.unpack("<qqHHi", payload[index : index + 24])
                for index in range(0, len(payload), 24)
            ]
            self.assertEqual(len(events), 6)
            self.assertEqual(events[0][3:], (input_helper.ABS_MT_SLOT, 0))
            self.assertEqual(events[1][3], input_helper.ABS_MT_TRACKING_ID)
            self.assertEqual(events[2][3:], (input_helper.ABS_MT_POSITION_X, 663))
            self.assertEqual(events[3][3:], (input_helper.ABS_MT_POSITION_Y, 0))
            self.assertEqual(events[-1][2:], (input_helper.EV_SYN, 0, 0))
            self.assertTrue(injector._down)
            self.assertEqual(injector.status()["x"], 663)
            self.assertEqual(injector.status()["y"], 0)
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_up_sequence(self) -> None:
        injector, read_fd, write_fd = self.make_injector()
        try:
            injector.down(300, 400)
            os.read(read_fd, 4096)
            injector.up()
            payload = os.read(read_fd, 4096)
            events = [
                struct.unpack("<qqHHi", payload[index : index + 24])
                for index in range(0, len(payload), 24)
            ]
            self.assertEqual(len(events), 3)
            self.assertEqual(events[1][3], input_helper.ABS_MT_TRACKING_ID)
            self.assertEqual(events[1][4], -1)
            self.assertFalse(injector._down)
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_move_recovers_when_down_was_rejected_before_ready(self) -> None:
        injector, read_fd, write_fd = self.make_injector()
        try:
            injector._fifo_ready_at = time.monotonic() + 60.0
            injector.down(300, 400)
            self.assertFalse(injector._down)
            with self.assertRaises(BlockingIOError):
                os.read(read_fd, 4096)

            injector._fifo_ready_at = 0.0
            injector.move(320, 420)
            self.assertTrue(injector._down)
            payload = os.read(read_fd, 4096)
            events = [
                struct.unpack("<qqHHi", payload[index : index + 24])
                for index in range(0, len(payload), 24)
            ]
            self.assertEqual(len(events), 6)  # a full down sequence
            self.assertEqual(events[2][3:], (input_helper.ABS_MT_POSITION_X, 320))
            self.assertEqual(events[3][3:], (input_helper.ABS_MT_POSITION_Y, 420))
            self.assertEqual(injector.status()["x"], 320)
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_not_ready_rejects_events(self) -> None:
        injector, read_fd, write_fd = self.make_injector()
        try:
            injector._fifo_ready_at = time.monotonic() + 60.0
            injector.down(300, 400)
            self.assertFalse(injector._down)
            with self.assertRaises(BlockingIOError):
                os.read(read_fd, 4096)
            self.assertFalse(injector.status()["ready"])
        finally:
            os.close(read_fd)
            os.close(write_fd)


if __name__ == "__main__":
    unittest.main()
