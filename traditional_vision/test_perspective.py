"""模拟俯视相机和白球，验证传统检测、透视测距及相机按键流程。"""

import json
from math import hypot, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from detector import detect
from perspective import BallPlane, Calibration, Layout
from preview import preview_camera


SIZE = (640, 480)
LAYOUT = Layout()


def project(x, y):
    # 相机比球心高 30 cm，俯角 atan(1/2)。由三维坐标直接算像素，独立于被测单应矩阵。
    depth = (2 * y + 30) / sqrt(5)
    return 320 + 640 * x / depth, 240 + 484 * (60 - y) / (2 * y + 30)


def simulated_frame(*positions):
    frame = np.full((480, 640, 3), (66, 55, 47), np.uint8)
    for x, y in positions:
        center = tuple(map(round, project(x, y)))
        depth = (2 * y + 30) / sqrt(5)
        axes = round(1280 / depth), round(968 / depth)
        cv2.ellipse(frame, center, axes, 0, 0, 360, (235, 239, 240), -1, cv2.LINE_AA)
    return frame


class PerspectiveTest(unittest.TestCase):
    def setUp(self):
        self.corners = [project(*xy) for xy in LAYOUT.targets[:4]]

    def test_coordinates_and_outside(self):
        plane = BallPlane(SIZE, LAYOUT, self.corners)
        for x, y in ((0, 60), (-12, 51), (9, 76), (13, 44)):
            np.testing.assert_allclose(plane.measure(project(x, y)), [x, y, hypot(x, y)], atol=0.001)
        for xy in ((0, 25), (0, 81), (25, 45), (-21, 75)):
            self.assertIsNone(plane.measure(project(*xy)))
        with self.assertRaises(ValueError):
            plane.check_size((1280, 720))

    def test_invalid_layout_and_corners(self):
        with self.assertRaises(ValueError):
            Layout(40, 80, 40)
        with self.assertRaises(ValueError):
            Layout(near_width_cm=0)
        for points in (self.corners[::-1], [(50, 50)] * 4, [(0, 0)] + self.corners[1:],
                       [(-2, 320)] + self.corners[1:]):
            with self.assertRaises(ValueError):
                BallPlane(SIZE, LAYOUT, points)

    def test_narrow_near_edge(self):
        # 21 cm 机位的模拟窄视角，镜头高出球心 19 cm，瞄准前方 60 cm 的球心。
        def narrow_project(x, y):
            depth = (60 * y + 19**2) / hypot(60, 19)
            return 320 + 820 * x / depth, 240 + 620 * 19 * (60 - y) / (60 * y + 19**2)

        self.assertLess(narrow_project(-20, 40)[0], 0)
        layout = Layout(near_width_cm=20)
        self.assertEqual(layout.targets, ((-10, 40), (10, 40), (20, 80), (-20, 80), (0, 60)))
        pixels = [narrow_project(*p) for p in layout.targets]
        plane = BallPlane(SIZE, layout, pixels[:4])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plane.json"
            plane.save(path, pixels[4])
            loaded = BallPlane.load(path)
            self.assertEqual(loaded.layout, layout)
            for x, y in ((0, 60), (-14, 60), (18, 76)):
                np.testing.assert_allclose(loaded.measure(narrow_project(x, y)), [x, y, hypot(x, y)], atol=0.001)
            self.assertIsNone(loaded.measure(narrow_project(-16, 60)))

    def test_stability_and_undo(self):
        state = Calibration(SIZE, LAYOUT)
        a, b = [detect(simulated_frame(xy)) for xy in LAYOUT.targets[:2]]
        for _ in range(8):
            state.observe(a)
        state.observe(b)
        with self.assertRaises(ValueError):
            state.record()
        for balls in ([], a + b):
            state.observe(balls)
            self.assertIsNone(state.stable_center())
        for _ in range(9):
            state.observe(a)
        state.record()
        self.assertEqual(len(state.points), 1)
        state.undo()
        self.assertEqual(state.points, [])

    def test_close_table_layout_with_missed_frames(self):
        layout = Layout(20, 40, 60)
        self.assertEqual(layout.targets, ((-10, 40), (10, 40), (10, 60), (-10, 60), (0, 50)))
        state = Calibration(SIZE, layout)
        for i, xy in enumerate(layout.targets):
            balls = detect(simulated_frame(xy))
            self.assertEqual(len(balls), 1)
            for frame in range(12):
                state.observe([] if frame in (1, 4, 8) else balls)
            self.assertIsNotNone(state.stable_center())
            state.record()
            if i == 1:
                with TemporaryDirectory() as tmp:
                    saved = Path(tmp) / "progress.json"
                    state.save_progress(saved)
                    with self.assertRaises(ValueError):
                        Calibration(SIZE, Layout(near_width_cm=20)).restore(saved)
                    state = Calibration(SIZE, layout)
                    state.restore(saved)
        self.assertLess(state.check[2], 1)
        self.assertIsNone(state.plane.measure(project(0, 65)))

    def test_camera_sequence(self):
        # 模拟前四次采样。故意将检查点右移 5 cm，验证它不会被用来拟合矩阵。
        targets = [*LAYOUT.targets[:4], (5, 60)]
        keys = ([-1] * 8 + [32]) * 5 + [13, ord("q")]
        frames = [simulated_frame(p) for p in targets]
        frames = [f for f in frames for _ in range(9)] + [frames[-1], simulated_frame((-10, 50), (13, 67))]
        with TemporaryDirectory() as tmp, patch("preview.cv2.VideoCapture") as capture, \
                patch("preview.cv2.waitKey", side_effect=keys), patch("preview.cv2.imshow") as show, \
                patch("preview.cv2.getWindowProperty", return_value=1), patch("preview.cv2.destroyAllWindows"):
            path = Path(tmp) / "标定.json"
            camera = capture.return_value
            camera.read.side_effect = [(True, f) for f in frames]
            camera.getBackendName.return_value = "SIMULATION"
            preview_camera(700, len(keys), False, calibrate=path, layout=LAYOUT)
            camera.release.assert_called_once()
            self.assertEqual(show.call_args.args[1].shape, (480, 970, 3))
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(data["check_error_cm"], 5, delta=0.6)
            plane = BallPlane.load(path)
            balls = detect(frames[-1])
            self.assertEqual(len(balls), 2)
            for ball, xy in zip(sorted(balls, key=lambda b: b.center[0]), [(-10, 50), (13, 67)]):
                np.testing.assert_allclose(plane.measure(ball.center)[:2], xy, atol=0.6)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    unittest.main()
