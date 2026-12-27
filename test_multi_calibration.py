"""用针孔投影测试多点直径标定和实际预览按键流程，所有文件仅写入临时目录。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from test_diameter import ASPECT, SIZE, project
from traditional_vision import preview
from traditional_vision.diameter import DiameterCalibration, DiameterMeter, MultiCalibration


class MultiTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "标定.json"
        self.meter = DiameterMeter(SIZE, 21, ASPECT, self.path)
        self.multi = MultiCalibration(self.meter, ["YOLO", "Traditional"])

    def record(self, cm, yolo=720, cv=700):
        sampling = self.multi.start()
        for _ in range(sampling.frames):
            sampling.observe({"YOLO": [project(0, cm, yolo)] if yolo else [],
                              "Traditional": [project(0, cm, cv)] if cv else []})
        self.multi.record(sampling)

    def test_independent_check_and_reload(self):
        self.record(40)
        self.record(50, yolo=700)
        self.record(60)
        self.record(55, yolo=725)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.meter.profiles)
        result = self.multi.results["YOLO"]
        self.assertAlmostEqual(result["focal_px"], 720)
        self.assertGreater(result["check_error_cm"], 0)
        self.assertLess(result["check_error_cm"], result["single_error_cm"])
        self.multi.undo()
        self.assertFalse(self.multi.results)
        self.record(55, yolo=710)
        self.multi.save()
        loaded = DiameterMeter(SIZE, 21, ASPECT, self.path)
        for method, f in (("YOLO", 720), ("Traditional", 700)):
            self.assertAlmostEqual(loaded.source(method)[1], f)
            reading = loaded.read(project(0, 47, f), method)
            self.assertAlmostEqual(reading.distance, 47)
            self.assertEqual(len(loaded.profiles[method]["points"]), 3)

    def test_repeat_missing_and_partial_update(self):
        old = dict(focal_px=690, reference_cm=50)
        self.meter.save({"Traditional": old})
        self.record(40)
        self.record(40)
        self.assertEqual(len(self.multi.steps), 1)
        self.record(50, cv=None)
        self.record(60)
        self.record(60)
        self.assertFalse(self.multi.complete)
        self.record(55)
        self.assertEqual(set(self.multi.save()), {"YOLO"})
        self.assertEqual(self.meter.profiles["Traditional"], old)

    def test_bad_check_no_write(self):
        for cm in (40, 50, 60):
            self.record(cm)
        self.record(55, yolo=780, cv=770)
        self.assertTrue(self.multi.complete)
        with self.assertRaises(ValueError):
            self.multi.save()
        self.assertFalse(self.path.exists())

    def test_bad_fit_no_write(self):
        self.record(40)
        self.record(50, yolo=790, cv=780)
        self.record(60)
        self.record(55)
        self.assertTrue(self.multi.complete)
        with self.assertRaises(ValueError):
            self.multi.save()
        self.assertFalse(self.path.exists())

    def test_layout(self):
        for layout in ((40, 40, 60, 45), (40, 50, 60, 50), (40, 50, 60, 70),
                       (0, 50, 60, 55), (40, 50, float("inf"), 55)):
            with self.assertRaises(ValueError):
                MultiCalibration.check_layout(layout)
        self.multi = MultiCalibration(self.meter, ["YOLO", "Traditional"], (42, 50, 58, 46))
        for cm in self.multi.distances:
            self.record(cm)
        self.assertEqual(len(self.multi.save()), 2)

    def test_camera_keys_cancel_undo_and_save(self):
        args = SimpleNamespace(reference_cm=50, height_cm=21, diameter_file=self.path)
        sequence = [(40, ord("m")), (40, 32), (40, ord("m")), (40, ord("M"))]
        for cm in (40, 50, 50, 60, 55):
            if cm == 50 and sequence[-1][0] == 50:
                sequence.append((50, ord("u")))
            sequence.append((cm, 32))
            sequence.extend([(cm, -1)] * DiameterCalibration.frames)
        sequence.extend([(55, 13), (55, ord("q"))])
        frames = {d: np.full((480, 640, 3), d, np.uint8) for d, _ in sequence}

        def detect(frame):
            return [project(0, int(frame[0, 0, 0]))]

        with patch.object(preview, "detect", detect), patch.object(preview.cv2, "VideoCapture") as camera, \
                patch.object(preview.cv2, "waitKey", side_effect=[key for _, key in sequence]), \
                patch.object(preview.cv2, "imshow", lambda *args: None), \
                patch.object(preview.cv2, "getWindowProperty", return_value=1), \
                patch.object(preview.cv2, "destroyAllWindows"):
            camera.return_value.getBackendName.return_value = "SIMULATED"
            camera.return_value.read.side_effect = [(True, frames[d]) for d, _ in sequence]
            preview.preview_camera(700, None, False, diameter_options=args, yolo_detector=detect)
        self.assertEqual(len(DiameterMeter(SIZE, 21, ASPECT, self.path).profiles), 2)


if __name__ == "__main__":
    unittest.main()
