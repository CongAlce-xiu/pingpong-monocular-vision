"""YOLO 框中心、测距边界、同帧对照和切换按键测试，无需连接相机。"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pingpong import yolo_balls
from traditional_vision.perspective import BallPlane, Layout
from traditional_vision import preview


def result(*boxes):
    return SimpleNamespace(boxes=SimpleNamespace(
        xyxy=np.array(boxes, dtype=np.float32), conf=np.full(len(boxes), 0.8)))


class YoloDistanceTest(unittest.TestCase):
    def setUp(self):
        self.plane = BallPlane((640, 480), Layout(20, 40, 60),
                               [[120, 420], [520, 420], [420, 220], [220, 220]])
        self.balls = yolo_balls(result((300.5, 264, 339.75, 310), (40, 40, 80, 80)))

    def test_original_pixel_center_and_outside(self):
        self.assertEqual(self.balls[0].center, (320.125, 287.0))
        rows = list(preview.measurement_rows("YOLO", self.balls, self.plane))
        self.assertEqual(rows[0][1], "in")
        np.testing.assert_allclose(rows[0][-3:], (0, 50, 50), atol=0.05)
        self.assertEqual(rows[1][1], "out")
        self.assertEqual(rows[1][-3:], ("", "", ""))
        empty = list(preview.measurement_rows("YOLO", yolo_balls(result()), self.plane))
        self.assertEqual(empty[0][1], "no_detection")

    def test_switch_and_save_same_frame(self):
        frames = [np.full((480, 640, 3), i, np.uint8) for i in range(7)]
        calls = []

        def yolo(frame):
            calls.append(("YOLO", int(frame[0, 0, 0])))
            return self.balls

        def traditional(frame):
            calls.append(("Traditional", int(frame[0, 0, 0])))
            return []

        with TemporaryDirectory() as tmp, patch.object(preview, "detect", traditional), \
                patch.object(preview.cv2, "VideoCapture") as camera, \
                patch.object(preview.cv2, "waitKey", side_effect=map(ord, "sfsFtsq")), \
                patch.object(preview.cv2, "imshow"), patch.object(preview.cv2, "setWindowTitle"), \
                patch.object(preview.cv2, "getWindowProperty", return_value=1), \
                patch.object(preview.cv2, "destroyAllWindows"):
            camera.return_value.getBackendName.return_value = "SIMULATION"
            camera.return_value.read.side_effect = [(True, frame) for frame in frames]
            preview.preview_camera(700, None, False, Path(tmp), plane=self.plane, yolo_detector=yolo)
            self.assertEqual(calls, [("YOLO", 0), ("Traditional", 0), ("YOLO", 1),
                                     ("YOLO", 2), ("Traditional", 2), ("YOLO", 3), ("YOLO", 4),
                                     ("Traditional", 5), ("YOLO", 5), ("Traditional", 6)])
            camera.return_value.release.assert_called_once()
            captures = list(Path(tmp).iterdir())
            self.assertEqual(len(captures), 3)
            for folder in captures:
                raw = preview.read_image(folder / "original.png")
                index = int(raw[0, 0, 0])
                np.testing.assert_array_equal(raw, frames[index])
                for filename in ("detected.png", "comparison.png"):
                    self.assertEqual(preview.read_image(folder / filename).shape, (480, 970, 3))
                with (folder / "measurements.csv").open(encoding="utf-8-sig") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(rows[0]["method"], "YOLO" if index < 5 else "Traditional")
                for r in rows:
                    expected = r["d_cm"] if index == 0 and r["status"] == "in" else ""
                    self.assertEqual(r["filtered_d_cm"], expected)
                self.assertCountEqual([r["status"] for r in rows], ["in", "out", "no_detection"])


if __name__ == "__main__":
    unittest.main()
