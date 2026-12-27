"""已知球直径测距的几何、独立标定、异常输入和预览集成测试。"""

import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from traditional_vision import preview
from traditional_vision.detector import Ball, Settings
from traditional_vision.diameter import DiameterCalibration, DiameterMeter
from traditional_vision.perspective import BallPlane, Layout


SIZE = (640, 480)
ASPECT = Settings().aspect


def project(x, y, focal=720, pitch=13):
    # 独立的三维针孔投影。相机高 21 cm，球心高 2 cm。
    angle = math.radians(pitch)
    depth = y * math.cos(angle) + 19 * math.sin(angle)
    down = 19 * math.cos(angle) - y * math.sin(angle)
    u, v = 320 + focal * x / depth, 240 + focal / ASPECT * down / depth
    w, h = 4 * focal / depth, 4 * focal / ASPECT / depth
    box = tuple(map(round, (u-w/2, v-h/2, u+w/2, v+h/2)))
    return Ball(box, (u, v), 0.9, w)


class DiameterTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "直径.json"
        self.meter = DiameterMeter(SIZE, 21, ASPECT, self.path)

    def test_calibration_reload_and_independent_range(self):
        self.assertIsNone(self.meter.read(project(0, 50), "YOLO").distance)
        cal = DiameterCalibration(self.meter, 50, ["YOLO", "Traditional"])
        for i in range(cal.frames):
            cal.observe({"YOLO": [project(0, 50 if i > 2 else 75)],
                         "Traditional": [project(0, 50, 700)] if i % 2 else []})
        valid = cal.finish()
        self.assertEqual(valid["YOLO"]["samples"], 21)
        self.assertAlmostEqual(valid["YOLO"]["focal_px"], 720)
        meter = DiameterMeter(SIZE, 21, ASPECT, self.path)
        for name, f in (("YOLO", 720), ("Traditional", 700)):
            for x, y in ((0, 40), (10, 75), (-12, 65)):
                reading = meter.read(project(x, y, f), name)
                self.assertEqual(reading.status, "calibrated")
                self.assertAlmostEqual(reading.distance, math.hypot(x, y))
                self.assertNotAlmostEqual(reading.distance, reading.depth)
        with self.assertRaises(ValueError):
            DiameterMeter((1280, 720), 21, ASPECT, self.path)
        with self.assertRaises(ValueError):
            DiameterMeter(SIZE, 25, ASPECT, self.path)

    def test_reject_invalid_boxes_and_unstable_samples(self):
        cut = Ball((0, 200, 42, 240), (21, 220), 0.9)
        tall = Ball((240, 200, 253, 245), (246, 222), 0.9)
        self.assertEqual(self.meter.read(cut, "YOLO").status, "clipped")
        self.assertEqual(self.meter.read(tall, "YOLO").status, "bad_shape")
        cal = DiameterCalibration(self.meter, 50, ["YOLO", "Traditional"])
        for i in range(cal.frames):
            cal.observe({"YOLO": [project(0, 40 if i % 2 else 60)], "Traditional": [cut, tall]})
        self.assertFalse(cal.finish())
        self.assertFalse(self.path.exists())

    def test_size_outside_grid_and_estimate(self):
        layout = Layout(20, 40, 60)
        plane = BallPlane(SIZE, layout, [project(*p).center for p in layout.targets[:4]])
        meter = DiameterMeter(SIZE, 21, ASPECT, self.path, plane)
        far = project(0, 80)
        self.assertIsNone(plane.measure(far.center))
        self.assertAlmostEqual(meter.read(far, "YOLO").distance, 80, places=3)
        self.assertEqual(meter.read(far, "YOLO").status, "estimated")
        self.assertFalse(self.path.exists())

    def test_keys_calibrate_switch_save_without_plane(self):
        args = SimpleNamespace(reference_cm=50, height_cm=21, diameter_file=self.path)
        keys = [ord("c")] + [-1] * DiameterCalibration.frames + [ord("t"), ord("s"), ord("q")]
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch.object(preview, "detect", return_value=[project(0, 50, 700)]), \
                patch.object(preview.cv2, "VideoCapture") as camera, \
                patch.object(preview.cv2, "waitKey", side_effect=keys), \
                patch.object(preview.cv2, "imshow"), patch.object(preview.cv2, "setWindowTitle"), \
                patch.object(preview.cv2, "getWindowProperty", return_value=1), \
                patch.object(preview.cv2, "destroyAllWindows"):
            camera.return_value.getBackendName.return_value = "SIMULATED"
            camera.return_value.read.return_value = True, frame
            preview.preview_camera(700, None, False, self.path.parent, diameter_options=args,
                                   yolo_detector=lambda frame: [project(0, 50)])
        with next(self.path.parent.glob("*/measurements.csv")).open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["method"] for r in rows], ["Traditional", "YOLO"])
        self.assertEqual(float(rows[0]["filtered_size_d_cm"]), 50)
        self.assertEqual(rows[1]["filtered_size_d_cm"], "")
        for row in rows:
            self.assertEqual(row["size_status"], "calibrated")
            self.assertEqual(row["status"], "disabled")
            self.assertEqual(row["d_cm"], "")
            self.assertEqual(float(row["size_d_cm"]), 50)


if __name__ == "__main__":
    unittest.main()
