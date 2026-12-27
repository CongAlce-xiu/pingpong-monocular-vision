"""固定机位下，用同一颗落地球的球心标定水平面。长度单位为厘米。"""

import json
from collections import deque
from dataclasses import asdict, dataclass
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


DEFAULT_PATH = Path(__file__).resolve().with_name("ball_plane.json")


@dataclass(frozen=True)
class Layout:
    width_cm: float = 40.0
    near_cm: float = 40.0
    far_cm: float = 80.0
    near_width_cm: float | None = None
    rows_cm: tuple[float, ...] = ()

    def __post_init__(self):
        if self.near_width_cm is None:
            object.__setattr__(self, "near_width_cm", self.width_cm)
        object.__setattr__(self, "rows_cm", tuple(self.rows_cm))
        if self.rows_cm and (len(self.rows_cm) != 4 or self.near_width_cm != self.width_cm
                             or self.rows_cm[0] != self.near_cm or self.rows_cm[-1] != self.far_cm
                             or not np.all(np.diff(self.rows_cm) > 0)):
            raise ValueError("四排距离须从近到远递增，且与标定区边界一致")
        if not (np.isfinite([self.width_cm, self.near_width_cm, self.near_cm, self.far_cm]).all()
                and min(self.width_cm, self.near_width_cm) > 0 and 0 <= self.near_cm < self.far_cm):
            raise ValueError("近边和远边宽度须大于 0，且 0 ≤ 近边距离 < 远边距离")

    @property
    def targets(self):
        left_right_near = self.near_width_cm / 2
        left_right_far = self.width_cm / 2
        near, far = self.near_cm, self.far_cm
        # 边界按顺时针排列，保留旧版四角加中心检查点的顺序。
        return ((-left_right_near, near), (left_right_near, near),
                (left_right_far, far), (-left_right_far, far), (0, (near + far) / 2))

    @property
    def capture_targets(self):
        if not self.rows_cm:
            return self.targets
        half = self.width_cm / 2
        return tuple((x, y) for y in self.rows_cm for x in (-half, half))


FOUR_ROWS = Layout(10, 20, 50, rows_cm=(20, 30, 40, 50))


class BallPlane:
    def __init__(self, size, layout, pixels, height_cm=None):
        # 高度仅作为机位信息供直径法读取。
        if height_cm is not None and (not np.isfinite(height_cm) or height_cm <= 2):
            raise ValueError("镜头高度须大于球半径 2 cm")
        self.height_cm = height_cm
        self.size = tuple(size)
        self.layout = layout
        self.samples = samples = np.asarray(pixels, dtype=np.float32)
        count = 8 if layout.rows_cm else 4
        if (len(self.size) != 2 or not all(isinstance(n, int) and n > 0 for n in self.size)
                or samples.shape != (count, 2) or not np.isfinite(samples).all()
                or (samples < 0).any() or (samples >= self.size).any()):
            raise ValueError(f"标定点必须是原图范围内的 {count} 个球心")
        if layout.rows_cm:
            if (np.any(samples[::2, 0] >= samples[1::2, 0])
                    or np.any(samples[2:, 1] >= samples[:-2, 1])):
                raise ValueError("请从近到远，每排先左后右采集")
            self.pixels = p = samples[[0, 1, 7, 6]]
        else:
            self.pixels = p = samples
        # 相机朝向前方，图像的 v 轴向下。拒绝交叉、反序和近乎共线的四边形。
        if not (cv2.isContourConvex(p) and cv2.contourArea(p) >= 0.01 * np.prod(self.size)
                and p[0, 0] < p[1, 0] and p[3, 0] < p[2, 0]
                and p[0, 1] > p[3, 1] and p[1, 1] > p[2, 1]
                and np.min(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)) >= 15):
            raise ValueError("四个位置过近或顺序有误，请按左近、右近、右远、左远重新采集")
        world = np.asarray(layout.capture_targets[:count], dtype=np.float32)
        if layout.rows_cm:
            # method=0 使用全部八对坐标拟合，所有点都参与，误差单位为厘米。
            self.matrix, _ = cv2.findHomography(samples, world, method=0)
            if self.matrix is None or not np.isfinite(self.matrix).all() or np.linalg.matrix_rank(self.matrix) < 3:
                raise ValueError("无法求出稳定的透视变换，请检查点位")
            self.inverse = np.linalg.inv(self.matrix)
            self.boundary = cv2.convexHull(samples)
        else:
            self.matrix = cv2.getPerspectiveTransform(p, world)
            self.inverse = cv2.getPerspectiveTransform(world, p)
            self.boundary = p
        projected = cv2.perspectiveTransform(samples[None], self.matrix)[0]
        self.errors = np.linalg.norm(projected - world, axis=1)
        self.rmse = float(np.sqrt(np.mean(self.errors ** 2)))
        if not np.isfinite(self.rmse) or (not layout.rows_cm and self.errors.max() > 0.01):
            raise ValueError("无法求出稳定的透视变换，请扩大标定区")

    def check_size(self, size):
        if self.size != tuple(size):
            raise ValueError(f"当前分辨率 {tuple(size)} 与标定分辨率 {self.size} 不同，请重新标定")

    def measure(self, center):
        """返回 (右移、前向、平面直线距离)，标定区外不外推。"""
        if cv2.pointPolygonTest(self.boundary, tuple(map(float, center)), False) < 0:
            return None
        x, y = cv2.perspectiveTransform(np.array([[center]], np.float64), self.matrix)[0, 0]
        return float(x), float(y), hypot(x, y)

    def save(self, path, check_pixel=None):
        data = dict(version=2 if self.layout.rows_cm else 1, image_size=self.size,
                    layout=asdict(self.layout), ball_centers_px=self.samples.tolist())
        if self.layout.rows_cm:
            data.update(fit_rmse_cm=self.rmse, fit_errors_cm=self.errors.tolist())
        else:
            data["layout"].pop("rows_cm")
            result = self.measure(check_pixel) if check_pixel is not None else None
            if result is None:
                raise ValueError("检查点在标定区外，请重新摆放")
            x, y, _ = result
            data.update(check_center_px=check_pixel, check_xy_cm=[x, y],
                        check_error_cm=hypot(x, y - self.layout.targets[4][1]))
        if self.height_cm is not None:
            data["height_cm"] = self.height_cm
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp) / "plane.json"
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temp.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") not in (1, 2):
            raise ValueError("标定文件格式不支持，请使用 --calibrate 重新标定")
        try:
            return cls(data["image_size"], Layout(**data["layout"]), data["ball_centers_px"],
                       data.get("height_cm"))
        except (KeyError, TypeError) as exc:
            raise ValueError("标定文件缺少有效的尺寸或坐标") from exc


class Calibration:
    """每次按空格采纳最近几帧的稳定球心，避免用单帧偶然误检标定。"""

    names = ("左近", "右近", "右远", "左远", "中线检查点")
    samples = 9

    def __init__(self, size, layout):
        self.size = size
        self.layout = layout
        self.targets = layout.capture_targets
        if layout.rows_cm:
            self.names = tuple(f"第{i//2+1}排{'左' if i%2 == 0 else '右'}侧" for i in range(8))
        self.points = []
        self.history = deque(maxlen=self.samples + 3)
        self.plane = None
        self.check = None

    @property
    def complete(self):
        return len(self.points) == len(self.targets)

    def observe(self, balls):
        if len(balls) > 1:
            self.history.clear()
            return
        self.history.append(balls[0].center if balls else None)

    @property
    def recent_points(self):
        return [p for p in self.history if p is not None][-self.samples:]

    def stable_center(self):
        # 允许远处小球偶尔漏检，但不能用球离开画面之前的记录直接确认。
        points = self.recent_points
        if len(points) < self.samples or self.history[-1] is None:
            return None
        center = np.median(points, axis=0)
        if np.max(np.linalg.norm(np.asarray(points) - center, axis=1)) > 3:
            return None
        return center.tolist()

    def prompt(self):
        i = len(self.points)
        if self.complete and self.layout.rows_cm:
            return f"八点拟合均方根误差 {self.plane.rmse:.2f} cm。Enter 保存，U 撤销"
        if self.check is not None:
            x, y, error = self.check
            return (f"中心实测 X={x:+.1f}，Y={y:.1f}，位置误差 {error:.1f} cm。"
                    "按 Enter 保存并开始测距，U 撤销，R 重来")
        x, y = self.targets[i]
        return f"第 {i+1}/{len(self.targets)} 步，把球放在{self.names[i]} (X={x:+g}, Y={y:g}) cm，静止后按空格"

    def record(self):
        if self.complete:
            return
        point = self.stable_center()
        if point is None:
            raise ValueError("请在画面中只放一颗球，等最近 12 帧中有 9 帧球心稳定、出现 Ready 后再按空格")
        self._append_point(point)

    def save_progress(self, path):
        data = dict(image_size=self.size, layout=asdict(self.layout), points=self.points)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def restore(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("image_size") != list(self.size)
                or not isinstance(data.get("layout"), dict) or Layout(**data["layout"]) != self.layout):
            raise ValueError("标定进度的分辨率或布局与当前设置不同")
        points = np.asarray(data.get("points"), dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= len(self.targets)
                or not np.isfinite(points).all() or (points < 0).any() or (points >= self.size).any()):
            raise ValueError("标定进度中没有有效的球心记录")
        for point in points.tolist():
            self._append_point(point)

    def _append_point(self, point):
        if self.layout.rows_cm:
            i = len(self.points)
            if i % 2 and point[0] <= self.points[-1][0] + 5:
                raise ValueError("请把球移至本排右侧")
            if i >= 2 and point[1] >= self.points[i-2][1] - 2:
                raise ValueError("请移到更远一排，检查球心位置")
            if any(hypot(point[0]-u, point[1]-v) < 5 for u, v in self.points):
                raise ValueError("位置重复，请移到下一点")
            if i == len(self.targets)-1:
                self.plane = BallPlane(self.size, self.layout, [*self.points, point])
        elif len(self.points) == 4:
            result = self.plane.measure(point)
            if result is None:
                raise ValueError("检查点超出标定区，请把球移到近边和远边之间的中线检查点")
            x, y, _ = result
            self.check = (x, y, hypot(x, y - self.layout.targets[4][1]))
        else:
            if any(hypot(point[0]-u, point[1]-v) < 15 for u, v in self.points):
                raise ValueError("与已记录的位置太近，请移到下一处标记")
            if len(self.points) == 3:
                self.plane = BallPlane(self.size, self.layout, [*self.points, point])
        self.points.append(point)
        self.history.clear()

    def undo(self):
        if self.points:
            self.points.pop()
        self.check = None
        if self.layout.rows_cm or len(self.points) < 4:
            self.plane = None
        self.history.clear()
