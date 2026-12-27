"""按已知球直径估计光轴深度和桌面水平距离，单位为像素和厘米。"""

import json
from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


DIAMETER_FILE = Path(__file__).resolve().with_name("ball_diameter.json")
BALL_CM = 4.0


@dataclass(frozen=True)
class Reading:
    status: str
    width: float
    focal: float | None = None
    depth: float | None = None
    distance: float | None = None


class DiameterMeter:
    """两个检测器分别标定有效焦距，可在没有平面单应矩阵时独立测距。"""

    def __init__(self, size, height_cm, aspect, path=DIAMETER_FILE, plane=None):
        self.size = tuple(size)
        self.height = height_cm
        self.aspect = aspect
        self.path = Path(path)
        self.drop = height_cm - BALL_CM / 2  # 镜头中心到球心平面的垂直高差
        if not (isfinite(height_cm) and self.drop > 0 and isfinite(aspect) and aspect > 0):
            raise ValueError("镜头高度须大于球半径 2 cm，横纵焦距比须为正数")
        self.profiles = {}
        self.estimate = None
        if plane is not None:
            plane.check_size(size)
            self.estimate = self._estimate_from_marks(plane)
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("geometry") != self.geometry():
                raise ValueError("直径标定与分辨率、高度或横纵比不匹配，请用 --diameter-file 指定新文件")
            self.profiles = data.get("profiles")
            if not isinstance(self.profiles, dict):
                raise ValueError("直径标定文件缺少检测器参数")
            for record in self.profiles.values():
                f = record.get("focal_px") if isinstance(record, dict) else None
                if not isinstance(f, (float, int)) or not isfinite(f) or f <= 0:
                    raise ValueError("直径标定文件中的焦距无效")

    def geometry(self):
        return dict(image_size=list(self.size), height_cm=self.height,
                    diameter_cm=BALL_CM, fx_over_fy=self.aspect)

    def offset(self, center):
        # 主点近似为原图中心。将纵向像素偏移换成与 fx 同一尺度。
        u, v = center
        return hypot(u - self.size[0] / 2, (v - self.size[1] / 2) * self.aspect)

    def focal_at(self, center, width_px, distance_cm, span_cm=BALL_CM):
        # L² = 桌面距离² + 高差² = (实际宽度 / 像宽)² · (fx² + 偏移²)
        projected = hypot(distance_cm, self.drop) * width_px / span_cm
        square = projected**2 - self.offset(center)**2
        return sqrt(square) if square > 0 else None

    def _estimate_from_marks(self, plane):
        # 仅用原始标定点间距作初值，假定相机居中、横轴与两排标记近似平行。
        estimates = []
        for left, right in ((0, 1), (3, 2)):
            pair = plane.pixels[[left, right]].astype(float)
            span = plane.layout.targets[right][0] - plane.layout.targets[left][0]
            fx = self.focal_at(pair.mean(axis=0), pair[1, 0] - pair[0, 0],
                               plane.layout.targets[left][1], span)
            if fx is None:
                return None
            estimates.append(fx)
        return sum(estimates) / len(estimates)

    def source(self, method):
        if method in self.profiles:
            return "calibrated", self.profiles[method]["focal_px"]
        return ("estimated", self.estimate) if self.estimate else ("uncalibrated", None)

    def distance_at(self, center, width, focal):
        slant = hypot(focal, self.offset(center)) * BALL_CM / width
        return sqrt(slant**2 - self.drop**2) if slant > self.drop else None

    def read(self, ball, method):
        x1, y1, x2, y2 = ball.box
        w = ball.width_px if ball.width_px is not None else x2 - x1
        if min(x1, y1) <= 0 or x2 >= self.size[0] - 1 or y2 >= self.size[1] - 1:
            return Reading("clipped", w)
        # 被截断、过小或严重偏离球形的框不适合提供直径。
        if not isfinite(w) or w < 8 or y2 <= y1 or not 0.72 <= w / (y2 - y1) / self.aspect <= 1.35:
            return Reading("bad_shape", w)
        status, focal = self.source(method)
        if focal is None:
            return Reading(status, w)
        depth = focal * BALL_CM / w
        distance = self.distance_at(ball.center, w, focal)
        if distance is None:
            return Reading("bad_geometry", w, focal, depth)
        return Reading(status, w, focal, depth, distance)

    def save(self, profiles):
        if not profiles:
            return
        updated = {**self.profiles, **profiles}
        data = dict(geometry=self.geometry(), profiles=updated)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.path.parent) as temp:
            new = Path(temp) / "diameter.json"
            new.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            new.replace(self.path)
        self.profiles = updated


class DiameterCalibration:
    """一次采样同时处理两种检测结果。允许一个检测器失败，互不代用。"""

    frames = 24
    required = 9

    def __init__(self, meter, reference_cm, methods):
        if not isfinite(reference_cm) or reference_cm <= 0:
            raise ValueError("尺量水平距离必须大于 0 cm")
        self.meter = meter
        self.reference = reference_cm
        self.samples = {method: [] for method in methods}
        self.count = 0

    def observe(self, detections):
        self.count += 1
        for method, balls in detections.items():
            if len(balls) != 1:
                continue
            ball = balls[0]
            reading = self.meter.read(ball, method)
            if reading.status in ("clipped", "bad_shape"):
                continue
            # 标定时只接受中线附近的完整球，防止误用桌面边沿处的干扰物。
            if abs(ball.center[0] - self.meter.size[0] / 2) > self.meter.size[0] * 0.15:
                continue
            self.samples[method].append((*ball.center, reading.width))

    def candidates(self):
        """只返回稳定观测，供单点保存或多点标定暂存。"""
        valid = {}
        for method, samples in self.samples.items():
            if len(samples) < self.required:
                continue
            points = np.asarray(samples, dtype=float)
            middle = np.median(points, axis=0)
            stable = ((np.linalg.norm(points[:, :2] - middle[:2], axis=1) <= 4)
                      & (np.abs(points[:, 2] - middle[2]) <= middle[2] * 0.06))
            if stable.sum() < max(self.required, len(samples) * 0.7):
                continue
            u, v, w = np.median(points[stable], axis=0).tolist()
            focal = self.meter.focal_at((u, v), w, self.reference)
            if focal:
                valid[method] = dict(focal_px=focal, reference_cm=self.reference,
                                     center_px=[u, v], width_px=w, samples=int(stable.sum()))
        return valid

    def finish(self):
        valid = self.candidates()
        self.meter.save(valid)
        return valid


class MultiCalibration:
    """三个尺量点估计有效焦距，第四个位置只用来检查误差。"""

    defaults = (40, 50, 60, 55)

    @staticmethod
    def check_layout(distances):
        near, middle, far, check = distances
        if not (all(isfinite(v) for v in distances) and 0 < near < middle < far
                and near < check < far and check != middle):
            raise ValueError("前三个距离须为递增正数，检查距离须在首尾之间且不同于中间点")

    def __init__(self, meter, methods, distances=defaults):
        self.check_layout(distances)
        self.meter = meter
        self.methods = tuple(methods)
        self.distances = tuple(distances)
        self.steps = []
        self.message = ""
        self.results = {}

    @property
    def complete(self):
        return len(self.steps) == len(self.distances)

    def start(self):
        self.message = ""
        return DiameterCalibration(self.meter, self.distances[len(self.steps)], self.methods)

    def undo(self):
        if self.steps:
            self.steps.pop()
        self.results.clear()
        self.message = ""

    def record(self, sampling):
        if self.complete or sampling.count != sampling.frames or sampling.reference != self.distances[len(self.steps)]:
            raise ValueError("采样未完成或距离与当前步骤不符")
        accepted = {}
        self.message = "Retry: hold one ball still at center"
        for name, point in sampling.candidates().items():
            if self.steps and name not in self.steps[-1]:
                continue
            # 远处球应更小，球心在图像中更靠上。拦截重复采同一位置等摆放错误。
            if 0 < len(self.steps) < 3:
                last = self.steps[-1][name]
                if (point["width_px"] >= last["width_px"] or
                        point["center_px"][1] > last["center_px"][1] - 2):
                    self.message = "Retry: move ball farther away"
                    continue
            if len(self.steps) == 3:
                # 检查点应落在相邻两次观测之间，不允许在远点原地重复采集。
                left = 0 if self.distances[3] < self.distances[1] else 1
                near_y = self.steps[left][name]["center_px"][1]
                far_y = self.steps[left + 1][name]["center_px"][1]
                if not far_y + 2 <= point["center_px"][1] <= near_y - 2:
                    self.message = "Retry: verify check position"
                    continue
            accepted[name] = point
        if not accepted:
            return
        self.steps.append(accepted)
        self.message = ""
        if self.complete:
            self.results = {name: self._evaluate(name) for name in accepted}

    def _evaluate(self, name):
        points = [step[name] for step in self.steps[:3]]
        check = self.steps[3][name]
        focal = float(np.median([p["focal_px"] for p in points]))

        def error(point, fx):
            d = self.meter.distance_at(point["center_px"], point["width_px"], fx)
            return None if d is None else abs(d - point["reference_cm"])

        fit = [error(p, focal) for p in points]
        check_error = error(check, focal)
        # 三个标定点的残差和独立检查误差都要满足要求，阻止明显错放的点写入文件。
        passed = (all(e is not None and e <= max(3, p["reference_cm"] * 0.08)
                      for p, e in zip(points, fit)) and check_error is not None and check_error <= 3)
        return dict(focal_px=focal, points=points, check=check, fit_errors_cm=fit,
                    single_error_cm=error(check, points[1]["focal_px"]),
                    check_error_cm=check_error, passed=passed)

    def save(self):
        valid = {name: r for name, r in self.results.items() if r["passed"]}
        if not valid:
            raise ValueError("没有通过检查的多点标定结果")
        self.meter.save(valid)
        return valid
