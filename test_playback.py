"""Run the referee loop headlessly with real OpenCV and scripted detections."""

from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np


class Detector:
    names = ["Robot with blue bumper", "Robot with red bumper"]

    def __init__(self, path):
        self.calls = 0

    def __call__(self, frame, **kwargs):
        self.calls += 1
        boxes = [
            SimpleNamespace(cls=[i], conf=[0.95], xyxy=[[x, 300, x + 100, 400]])
            for i, x in enumerate((150, 240))
        ]
        return [SimpleNamespace(cpu=lambda: SimpleNamespace(boxes=boxes))]


class PlaybackTests(unittest.TestCase):
    def replay(self, start_key):
        with ExitStack() as stack:
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            video = str(directory / "test.avi")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 20, (640, 480))
            self.assertTrue(writer.isOpened())
            for _ in range(60):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            writer.release()
            for name in ("namedWindow", "resizeWindow", "moveWindow", "imshow",
                         "setMouseCallback", "destroyAllWindows"):
                stack.enter_context(patch.object(cv2, name))
            keys = list(map(ord, f"brct{start_key} ")) + [-1] * 30 + [ord(" ")] + [-1] * 60
            stack.enter_context(patch.object(cv2, "waitKeyEx", side_effect=keys))
            stack.enter_context(patch("builtins.input", return_value=video))
            stack.enter_context(patch("time.sleep"))
            stack.enter_context(patch.dict(sys.modules, {
                "ultralytics": SimpleNamespace(YOLO=Detector),
                "torch": SimpleNamespace(set_num_threads=lambda n: None,
                                         cuda=SimpleNamespace(is_available=lambda: False)),
                "tkinter": None,
            }))
            stack.enter_context(redirect_stdout(io.StringIO()))
            # Isolate the test from a user's saved field calibration.
            script = shutil.copy(Path(__file__).with_name("yolo_live.py"), directory)
            result = runpy.run_path(script)
            self.assertEqual(result["model"].calls, 31)
            self.assertEqual(len(result["foul_log"]), 1)
            event = result["foul_log"][0]
            self.assertEqual(event["alliance"], "RED")
            self.assertIsNotNone(event["offender_tid"])
            self.assertIsNotNone(event["affected_tid"])
            self.assertNotEqual(event["offender_tid"], event["affected_tid"])
            self.assertAlmostEqual(event["source_seconds"], 0.45)
            self.assertAlmostEqual(event["phase_seconds"], 0.25)
            return event

    def test_tower_contact_across_pause(self):
        self.assertEqual(self.replay("e")["description"], "ENDGAME TOWER")

    def test_auto_contact_across_pause(self):
        self.assertEqual(self.replay("p")["description"], "AUTO CROSS-LINE CONTACT")


if __name__ == "__main__":
    unittest.main()
