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
    calibrated = False
    pin = False
    hide = True
    names = ["Robot with blue bumper", "Robot with red bumper"]

    def __init__(self, path):
        self.calls = 0

    def __call__(self, frame, **kwargs):
        self.calls += 1
        boxes = [
            SimpleNamespace(cls=[i], conf=[0.95], xyxy=[[x, 300, x + 100, 400]])
            for i, x in enumerate((150, 240))
        ]
        if self.calibrated:
            # Two inches apart in the field. Trimmed pixel bands are six
            # pixels apart, so the uncalibrated test would reject this pair.
            boxes[0].xyxy = [[180, 300, 214, 400]]
            boxes[1].xyxy = [[216, 300, 250, 400]]
            if self.pin:
                boxes[0].xyxy = [[1, 300, 35, 400]]
                boxes[1].xyxy = [[37, 300, 71, 400]]
            first_missing = 18 if self.pin else 10
            if self.hide and first_missing <= self.calls < first_missing + 6:
                boxes.pop()
        return [SimpleNamespace(cpu=lambda: SimpleNamespace(boxes=boxes, orig_img=frame))]


class PlaybackTests(unittest.TestCase):
    def replay(self, start_key, calibrated=False, pin=False, hide=True):
        with ExitStack() as stack:
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            stack.enter_context(patch.object(Detector, "calibrated", calibrated))
            stack.enter_context(patch.object(Detector, "pin", pin))
            stack.enter_context(patch.object(Detector, "hide", hide))
            frames = 100 if pin else 60
            if calibrated:
                (directory / "field_calibration.json").write_text(
                    '{"points":[[0,100],[651.2,100],[651.2,417.7],[0,417.7]]}'
                )
            video = str(directory / "test.avi")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 20, (640, 480))
            self.assertTrue(writer.isOpened())
            for _ in range(frames):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            writer.release()
            for name in ("namedWindow", "resizeWindow", "moveWindow", "imshow",
                         "setMouseCallback", "destroyAllWindows"):
                stack.enter_context(patch.object(cv2, name))
            keys = list(map(ord, f"brct{start_key} ")) + [-1] * 30 + [ord(" "), ord("h")] + [-1] * frames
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
            self.assertEqual(result["model"].calls, 1 + frames // 2)
            if calibrated:
                self.assertIsNotNone(result["field_homography"])
                self.assertEqual([r["tid"] for r in result["robots"]], [0, 1])
            self.assertEqual(len(result["foul_log"]), 1)
            event = result["foul_log"][0]
            self.assertEqual(event["alliance"], "RED")
            self.assertIsNotNone(event["offender_tid"])
            self.assertIsNotNone(event["affected_tid"])
            self.assertNotEqual(event["offender_tid"], event["affected_tid"])
            if not pin:
                self.assertAlmostEqual(event["source_seconds"], 0.45)
                self.assertAlmostEqual(event["phase_seconds"], 0.25)
            return event

    def test_tower_contact_across_pause(self):
        self.assertEqual(self.replay("e")["description"], "ENDGAME TOWER")

    def test_calibrated_tower_contact_through_occlusion(self):
        self.assertEqual(self.replay("e", calibrated=True)["description"], "ENDGAME TOWER")

    def test_calibrated_auto_contact_through_occlusion(self):
        self.assertEqual(self.replay("p", calibrated=True)["description"], "AUTO CROSS-LINE CONTACT")

    def test_pin_clock_excludes_hidden_interval(self):
        baseline = self.replay("e", calibrated=True, pin=True, hide=False)
        hidden = self.replay("e", calibrated=True, pin=True)
        self.assertEqual(hidden["description"], "G418 PIN")
        self.assertAlmostEqual(hidden["source_seconds"] - baseline["source_seconds"], 0.7, delta=0.11)

    def test_auto_contact_across_pause(self):
        self.assertEqual(self.replay("p")["description"], "AUTO CROSS-LINE CONTACT")


if __name__ == "__main__":
    unittest.main()
