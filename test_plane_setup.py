"""相机机位变化的透视标定测试，不修改真实参数。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from plane_setup import PlaneSetup, calibrate
from traditional_vision.perspective import FOUR_ROWS, BallPlane, Calibration
from traditional_vision.perspective_view import camera_grid
from test_diameter import project


class PlaneSetupTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "plane.json"
        self.file.write_text("original")
        self.state = PlaneSetup((640, 480))

    def test_edit_and_manual_selection(self):
        s = self.state
        with self.assertRaises(ValueError):
            s.handle(13, self.file)
        for key in "32.5\t12\t35\t65\r":
            s.handle(ord(key), self.file)
        self.assertEqual(s.cal.layout.targets[0], (-12, 35))
        for x,y in s.cal.layout.targets:
            u,v = project(x,y).center
            s.mouse(cv2.EVENT_LBUTTONDOWN, round(s.x + u*s.scale), round(s.y+v*s.scale), 0, None)
            s.handle(32, self.file)
        self.assertEqual(self.file.read_text(), "original")
        self.assertLess(s.cal.check[2], 0.5)
        s.handle(13, self.file)
        self.assertEqual(BallPlane.load(self.file).height_cm, 32.5)
        backup = next((self.file.parent / "calibration_backups").glob("*.json"))
        self.assertEqual(backup.read_text(), "original")

    def test_auto_capture_and_undo(self):
        s = self.state
        for key in "26\r":
            s.handle(ord(key), self.file)
        for _ in range(9):
            s.cal.observe([project(-10,40)])
        s.handle(32, self.file)
        self.assertEqual(len(s.cal.points), 1)
        s.handle(ord("U"),self.file)
        self.assertFalse(s.cal.points)
        s.handle(ord("R"),self.file)
        self.assertIsNone(s.cal)
        self.assertEqual(self.file.read_text(), "original")

    def test_four_rows_save_reload_and_fit(self):
        s = PlaneSetup((640, 480), 9.33, FOUR_ROWS)
        s.handle(13, self.file)
        targets = [(x,y) for y in (20,30,40,50) for x in (-5,5)]
        self.assertEqual(list(s.cal.targets), targets)
        # 9.33 cm 机位，镜头中心与球心高差 7.33 cm。
        def pixel(x,y):
            return (320 + 750*x/y, 210 + 560*7.33/y)
        for i, xy in enumerate(targets):
            u, v = pixel(*xy)
            s.mouse(cv2.EVENT_LBUTTONDOWN, round(s.x+u*s.scale), round(s.y+v*s.scale), 0, None)
            s.handle(32, self.file)
            if i < 7:
                self.assertIsNone(s.cal.plane)
                self.assertIsNone(s.handle(13, self.file))
        self.assertTrue(s.cal.complete)
        self.assertEqual(self.file.read_text(), "original")
        s.handle(ord("u"), self.file)
        self.assertIsNone(s.cal.plane)
        s.cal._append_point(pixel(5,50))
        s.handle(13, self.file)
        p = BallPlane.load(self.file)
        self.assertEqual(p.samples.shape, (8,2))
        self.assertEqual(p.height_cm, 9.33)
        self.assertLess(p.rmse, 0.3)
        self.assertAlmostEqual(p.measure(pixel(0,35))[1], 35, delta=0.3)
        self.assertIsNone(p.measure(pixel(6,35)))
        camera_grid(np.zeros((480,640,3),np.uint8),p)
        changed = p.samples.copy()
        changed[2,1] += 5
        alternate = BallPlane(p.size, p.layout, changed)
        self.assertFalse(np.allclose(p.matrix, alternate.matrix))

    def test_four_rows_order_and_resume(self):
        s = Calibration((640,480), FOUR_ROWS)
        s._append_point((150,405))
        with self.assertRaises(ValueError):
            s._append_point((100,405))
        s._append_point((470,405))
        with self.assertRaises(ValueError):
            s._append_point((150,410))
        s.save_progress(self.file)
        resumed = Calibration((640,480), FOUR_ROWS)
        resumed.restore(self.file)
        self.assertEqual(len(resumed.points), 2)

    def test_live_workflow(self):
        frame = np.zeros((480,640,3), np.uint8)
        points = [(-10,40),(10,40),(10,60),(-10,60),(0,50)]
        balls = iter([[]]+[[project(x,y)] for x,y in points for _ in range(9)]+[[]])
        keys = [13]+([-1]*8+[32])*5+[13]
        with patch.object(cv2,"VideoCapture") as camera, patch.object(cv2,"setMouseCallback"), \
                patch.object(cv2,"waitKey",side_effect=keys), patch.object(cv2,"imshow", lambda *a: None), \
                patch.object(cv2,"getWindowProperty",return_value=1):
            camera.read.return_value = True, frame
            plane = calibrate("test",camera,lambda frame: next(balls),self.file,27,None)
        self.assertEqual(plane.height_cm,27)
        self.assertAlmostEqual(plane.measure(project(0,50).center)[2],50,places=3)
