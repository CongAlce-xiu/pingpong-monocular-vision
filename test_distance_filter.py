"""无相机测试，复现测距抖动、运动、目标重排与短时漏检。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from test_diameter import ASPECT, SIZE, project
from traditional_vision.diameter import DiameterMeter
from traditional_vision.distance_filter import DistanceTracker, PixelFilter
from traditional_vision.perspective import BallPlane, Layout


class DistanceFilterTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        layout = Layout(20, 40, 60)
        self.plane = BallPlane(SIZE, layout, [project(*p).center for p in layout.targets[:4]])
        self.meter = DiameterMeter(SIZE, 21, ASPECT, Path(tmp.name) / "diameter.json", self.plane)
        self.tracker = DistanceTracker()

    def update(self, t, *balls):
        return self.tracker.update(balls, t, self.plane, self.meter, "YOLO")

    def test_static_readings_and_single_spike(self):
        ball = project(0, 50)
        rng = np.random.default_rng(42)
        rows = []
        for i in range(200):
            noisy = replace(ball, center=tuple(rng.normal(ball.center, 1)),
                            width_px=rng.normal(ball.width_px, 1.5))
            f, = self.update(i / 20, noisy)
            rows.append((self.plane.measure(noisy.center)[2], f.plane_xyz[2],
                         self.meter.read(noisy, "YOLO").distance, f.size_d))
        raw_p, filt_p, raw_s, filt_s = np.std(rows, axis=0)
        self.assertLess(filt_p, raw_p * 0.75)
        self.assertLess(filt_s, raw_s * 0.75)
        for i in range(6):
            self.update(10 + i / 20, ball)
        spike = replace(ball, width_px=ball.width_px + 9)
        f, = self.update(10.3, spike)
        self.assertAlmostEqual(f.size_d, 50, delta=0.3)

    def test_motion_and_stop(self):
        p = PixelFilter()
        path = [20] * 10 + list(range(23, 81, 3)) + [80] * 10
        output = [p.update(x, 0.05) for x in path]
        self.assertLessEqual(max(abs(a - b) for a, b in zip(path, output)), 6)
        self.assertTrue(all(x <= 80 for x in output))
        self.assertAlmostEqual(output[-1], 80)

    def test_order_gaps_and_timeout(self):
        a, b = project(-6, 50), project(6, 50)
        first, second = self.update(0, a, b)
        for t in (0.04, 0.08, 0.12):
            self.assertEqual(self.update(t), [])
        right, left = self.update(0.16, b, a)
        self.assertEqual((right.track_id, left.track_id), (second.track_id, first.track_id))
        for t in (0.18, 0.20, 0.22, 0.24):
            self.update(t)
        new, = self.update(0.26, a)
        self.assertNotEqual(new.track_id, left.track_id)
        later, = self.update(0.6, a)
        self.assertNotEqual(later.track_id, new.track_id)

    def test_invalid_current_frame_suppresses_distance(self):
        first, = self.update(0, project(0, 59))
        outside, = self.update(0.05, project(0, 61))
        self.assertEqual(first.track_id, outside.track_id)
        self.assertIsNone(outside.plane_xyz)
        self.assertIsNotNone(outside.size_d)
        bad, = self.update(0.1, replace(project(0, 59), width_px=4))
        self.assertIsNone(bad.size_d)
        good, = self.update(0.15, project(0, 56))
        self.assertEqual(first.track_id, good.track_id)
        self.assertIsNotNone(good.size_d)


if __name__ == "__main__":
    unittest.main()
