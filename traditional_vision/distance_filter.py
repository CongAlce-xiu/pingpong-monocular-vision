"""给相邻帧的同一颗球匹配检测结果，平滑原始像素坐标和直径。"""

from collections import deque
from dataclasses import dataclass, replace
from math import dist
from statistics import median

import cv2
import numpy as np


class PixelFilter:
    """三帧中值抑制尖峰，匀速卡尔曼模型按实际采样间隔预测。"""

    def __init__(self):
        self.samples = deque(maxlen=3)
        self.kalman = cv2.KalmanFilter(2, 1, 0, cv2.CV_64F)
        self.kalman.measurementMatrix = np.array([[1., 0.]])

    def _start(self, value, sigma):
        self.kalman.statePost = np.array([[float(value)], [0.]])
        self.kalman.errorCovPost = np.diag([sigma**2, 30.**2])
        return value

    def update(self, value, dt, sigma=1.5):
        self.samples.append(float(value))
        # 连续三帧几乎完全相同时清掉残留速度，避免下一帧噪声引起反弹。
        if len(self.samples) == 1 or (len(self.samples) == 3 and max(self.samples) - min(self.samples) < 0.1):
            return self._start(value, sigma)

        observation = median(self.samples)
        # 状态为位置和速度。假设相邻帧间的加速度标准差为 65 px/s²。
        self.kalman.measurementNoiseCov = np.array([[sigma**2]])
        self.kalman.transitionMatrix = np.array([[1., dt], [0., 1.]])
        acceleration = np.array([0.5 * dt**2, dt])
        self.kalman.processNoiseCov = 65**2 * np.outer(acceleration, acceleration)
        prediction = self.kalman.predict()
        if abs(observation - prediction[0, 0]) > 4 * sigma:
            # 连续观测已确认较大位移，快速跟上新位置。
            return self._start(observation, sigma)
        position, speed = self.kalman.correct(np.array([[observation]])).ravel()
        # 中值约滞后一帧。只沿当前观测方向补偿，且不越过本帧测量值。
        delta = value - position
        correction = min(max(speed * dt, min(0, delta)), max(0, delta))
        # 球突然停下时，速度估计仍可能偏大。把结果限制在最近三次观测范围内。
        return float(min(max(self.samples), max(min(self.samples), position + correction)))


@dataclass(frozen=True)
class Filtered:
    track_id: int
    plane_xyz: tuple[float, float, float] | None
    size_d: float | None


class _Track:
    def __init__(self, track_id, ball, now):
        self.track_id = track_id
        self.last_seen = now
        self.last_ball = ball
        self.missed = 0
        self.x = PixelFilter()
        self.y = PixelFilter()
        self.width = PixelFilter()

    def cost(self, ball, now):
        # 按预测位置和球宽做一对一关联，检测框按置信度重排时仍能对应到原来的球。
        previous = self.last_ball
        w = ball.box[2] - ball.box[0]
        old_w = previous.box[2] - previous.box[0]
        if min(w, old_w) < 0.65 * max(w, old_w):
            return None
        dt = now - self.last_seen
        velocity = (self.x.kalman.statePost[1, 0], self.y.kalman.statePost[1, 0])
        expected = tuple(p + dt * v for p, v in zip(previous.center, velocity))
        gap = dist(expected, ball.center)
        limit = max(16, old_w * 0.85)
        if gap > limit:
            return None
        return (gap + abs(old_w - w)) / limit

    def update(self, ball, now, plane, meter, method):
        dt = now - self.last_seen
        self.last_seen = now
        self.last_ball = ball
        self.missed = 0
        center = (self.x.update(ball.center[0], dt), self.y.update(ball.center[1], dt))
        xyz = None
        if plane:
            raw = plane.measure(ball.center)
            if raw is not None:
                xyz = plane.measure(center) or raw

        distance = None
        if meter:
            raw_size = meter.read(ball, method)
            if raw_size.distance is None:
                self.width.samples.clear()
            else:
                # 宽框的边缘抖动更大，按球宽的 3% 估计噪声，保留 1.5 px 下限。
                sigma = max(1.5, 0.03 * raw_size.width)
                width = self.width.update(raw_size.width, dt, sigma)
                smoothed = replace(ball, center=center, width_px=width)
                distance = meter.read(smoothed, method).distance
                if distance is None:
                    # 快速靠近时，滞后的宽度可能与本帧框高不匹配。
                    distance = raw_size.distance
        return Filtered(self.track_id, xyz, distance)


class DistanceTracker:
    """只输出当前帧可见目标。最多跨过 3 帧漏检，时间上限为 0.25 秒。"""

    def __init__(self):
        self.tracks = []
        self.next_id = 1

    def update(self, balls, now, plane=None, meter=None, method="Traditional"):
        self.tracks = [t for t in self.tracks if now - t.last_seen <= 0.25 and t.missed <= 3]
        candidates = []
        for j, track in enumerate(self.tracks):
            track.missed += 1
            for i, ball in enumerate(balls):
                cost = track.cost(ball, now)
                if cost is not None:
                    candidates.append((cost, i, j))
        matches = {}
        used = set()
        for _, i, j in sorted(candidates):
            if i not in matches and j not in used:
                matches[i] = self.tracks[j]
                used.add(j)

        results = []
        for i, ball in enumerate(balls):
            track = matches.get(i)
            if track is None:
                track = _Track(self.next_id, ball, now)
                self.next_id += 1
                self.tracks.append(track)
            results.append(track.update(ball, now, plane, meter, method))
        return results
