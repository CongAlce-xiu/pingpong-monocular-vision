"""演示界面的同帧约束、误差计算、异常状态与录制节奏。"""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import demo
from test_diameter import ASPECT, SIZE, project
from traditional_vision.perspective import Layout


class DemoTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.image = np.zeros((480, 640, 3), np.uint8)
        layout = Layout(20, 40, 60)
        self.plane = demo.BallPlane(SIZE, layout, [project(*p).center for p in layout.targets[:4]])
        self.meter = demo.DiameterMeter(SIZE, 21, ASPECT, self.folder / "test.json", self.plane)

    def rows(self, balls, truth=None):
        s = demo.Sample(self.image, 2, (balls, 5), plane=self.plane, meter=self.meter)
        clean = demo.render(s, "测试", truth)
        self.assertEqual(clean.shape, (720, 1280, 3))
        folder = s.save(self.folder, clean, "test", truth)
        with (folder / "measurements.csv").open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    def test_reference_optional_and_same_center(self):
        a, b = self.rows([project(0, 50)], 48)
        self.assertEqual(a["cx_px"], b["cx_px"])
        self.assertEqual(a["cy_px"], b["cy_px"])
        self.assertEqual(b["status"], "estimated")
        for row in (a, b):
            self.assertAlmostEqual(float(row["absolute_error_cm"]), 2, places=2)
        a, b = self.rows([project(0, 65)])
        self.assertEqual(a["status"], "out")
        self.assertFalse(a["distance_cm"])
        self.assertTrue(b["distance_cm"])
        self.assertFalse(b["absolute_error_cm"])

    def test_ambiguous_scene(self):
        for balls in ([], [project(0, 50), project(8, 50)]):
            for row in self.rows(balls, 45):
                self.assertFalse(row["distance_cm"])
                self.assertFalse(row["absolute_error_cm"])

    def test_pause_switch_and_save(self):
        keys = list(map(ord, " 2g48")) + [13, ord("s"), ord("q")]
        args = SimpleNamespace(plane=demo.DEFAULT_PATH, weights=None, camera="0", replay=False,
                               height_cm=21, diameter_file=self.meter.path, output_dir=self.folder)
        calls = []

        def detector(frame):
            calls.append(int(frame[0, 0, 0]))
            return [project(0, 50)]

        with patch.object(demo, "load_yolo_detector", return_value=(detector, "ball")), \
                patch.object(demo, "detect", detector), patch.object(demo.cv2, "VideoCapture") as camera, \
                patch.object(demo.cv2, "waitKey", side_effect=keys), patch.object(demo.cv2, "namedWindow"), \
                patch.object(demo.cv2, "getWindowProperty", return_value=1), patch.object(demo.cv2, "resizeWindow"), \
                patch.object(demo.cv2, "imshow"), patch.object(demo.cv2, "destroyAllWindows"):
            camera.return_value.read.side_effect = [(True, self.image + i + 1) for i in range(len(keys))]
            demo.run(args)
        self.assertEqual(calls, [0, 0, 1, 1])
        camera.return_value.release.assert_called_once()
        folder = next(self.folder.glob("*/original.png")).parent
        self.assertTrue((demo.read_image(folder / "original.png") == 1).all())
        with (folder / "measurements.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(float(next(csv.DictReader(stream))["reference_cm"]), 48)

    def test_movie_timing(self):
        with patch.object(demo.cv2, "VideoWriter") as writer:
            rec = demo.Recorder(self.folder, self.image, 0)
            rec.update(self.image, 0.02)
            rec.update(self.image, 0.27)
            rec.update(self.image, 0.99)
            rec.close()
            self.assertEqual(writer.return_value.write.call_count, 20)
            writer.return_value.release.assert_called_once()
