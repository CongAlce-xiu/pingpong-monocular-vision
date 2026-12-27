"""OpenMV 收球车的灰度霍夫圆与圆内颜色验证流程的 OpenCV 实现。"""

from dataclasses import dataclass
from math import pi

import cv2
import numpy as np


@dataclass(frozen=True)
class Ball:
    box: tuple[int, int, int, int]
    center: tuple[float, float]
    score: float
    width_px: float | None = None  # 在原始画面中的浮点直径，避免用取整后的绘图框测距


@dataclass(frozen=True)
class Settings:
    aspect: float = 1 / 0.755
    min_radius: int = 11
    max_radius: int = 107
    max_saturation: int = 65
    min_score: float = 0.72
    recovery_score: float = 0.78


ANGLES = np.linspace(0, 2 * pi, 48, endpoint=False)
UNIT_CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - overlap
    return overlap / union if union else 0.0


def sample_rings(image, center, radius, fractions):
    radii = radius * np.asarray(fractions)[:, None, None]
    points = np.rint(center + radii * UNIT_CIRCLE).astype(np.int32)
    x = np.clip(points[..., 0], 0, image.shape[1] - 1)
    y = np.clip(points[..., 1], 0, image.shape[0] - 1)
    return image[y, x].astype(np.float32)


def circle_score(gray, saturation, center, radius, settings):
    # 在圆内取样，保留低饱和度、有一定亮度的白球。
    inner_saturation = sample_rings(saturation, center, radius, (0.35, 0.55, 0.70))
    white = float(np.mean(inner_saturation <= settings.max_saturation))
    if white < 0.85:
        return 0.0
    bands = sample_rings(gray, center, radius, (0.35, 0.55, 0.70, 0.79, 0.87, 0.94,
                                              1.01, 1.08, 1.15, 1.23, 1.31, 1.44))
    if np.median(bands[:3]) < 80:
        return 0.0

    edge_change = bands[4] - bands[9]
    # 阴影内部通常比周围暗，球在亮暗交界处仍可保留部分背光边缘。
    if np.mean(edge_change <= -7) >= 0.66:
        return 0.0
    edge_pixels = np.abs(edge_change) >= 8
    edge_by_quadrant = edge_pixels.reshape(4, 12).mean(axis=1)
    edge = float(edge_by_quadrant.mean())
    weakest_edge = float(edge_by_quadrant.min())
    if edge < 0.62 or weakest_edge < 0.33:
        return 0.0

    # 左右扇区允许背光，但需要看到色块在预计球缘附近结束。
    side_coverage = np.roll(edge_pixels, 6).reshape(4, 12).mean(axis=1)[[0, 2]].min()
    if side_coverage < 0.50:
        return 0.0

    gradients = np.abs(np.diff(bands[2:11], axis=0))
    rim = gradients[2:6].max(axis=0)
    interior = gradients[:2].max(axis=0)
    exterior = gradients[6:].max(axis=0)
    on_rim = (rim >= 5) & (rim >= 1.20 * interior) & (rim >= 0.90 * exterior)
    rim_fraction = float(on_rim.mean())
    if rim_fraction < 0.52 or on_rim.reshape(4, 12).mean(axis=1).min() < 0.17:
        return 0.0
    if rim_fraction < 0.76:
        outside_change = np.abs(bands[4] - bands[11]) >= 10
        outside_sides = np.roll(outside_change, 6).reshape(4, 12).mean(axis=1)[[0, 2]].min()
        if outside_sides < 0.65:
            return 0.0

    return 0.28 * white + 0.28 * edge + 0.26 * rim_fraction + 0.18 * weakest_edge


def small_ball_score(gray, saturation, center, radius, settings):
    """小球靠近桌沿时，一侧灰度跳变很弱。用独立的亮色闭合轮廓复核霍夫圆。"""
    if radius > 22:
        return 0.0
    inner = sample_rings(gray, center, radius, (0.0, 0.3, 0.5, 0.7))
    bright = float(np.median(inner))
    white = sample_rings(saturation, center, radius, (0.3, 0.55, 0.7))
    if bright < 145 or np.mean(white <= settings.max_saturation) < 0.90:
        return 0.0
    outer = sample_rings(gray, center, radius, (1.25, 1.40))
    if bright - np.median(outer) < 40:
        return 0.0

    u, v = map(round, center)
    pad = round(1.65 * radius)
    x0, y0 = max(0, u - pad), max(0, v - pad)
    roi = np.s_[y0:v+pad+1, x0:u+pad+1]
    mask = cv2.inRange(gray[roi], max(128, round(bright * 0.70)), 255)
    mask[saturation[roi] > settings.max_saturation] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.pointPolygonTest(contour, (u - x0, v - y0), False) < 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        # 只接纳完整、近圆且和霍夫圆同心的独立亮斑，过滤鼠标和耳机盒的局部弧线。
        if (x == 0 or y == 0 or x + w >= mask.shape[1] or y + h >= mask.shape[0]
                or min(w, h) < 0.8 * max(w, h)):
            continue
        (cx, cy), r = cv2.minEnclosingCircle(contour)
        offset = np.hypot(cx + x0 - center[0], cy + y0 - center[1])
        if not 0.8 * radius <= r <= 1.15 * radius or offset > 0.24 * radius:
            continue
        area = cv2.contourArea(contour)
        roundness = 4 * pi * area / cv2.arcLength(contour, True)**2
        fill = area / (pi * r**2)
        if roundness >= 0.78 and fill >= 0.69:
            return (roundness + fill) / 2
    return 0.0


def find_balls(gray, saturation, scale_x, scale_y, settings, recovery=False):
    height, width = gray.shape
    if recovery:
        # 仅在首轮无结果时增强局部对比度。验色和边缘检查仍使用原灰度图。
        search_image = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(8, 8)).apply(gray)
        edge_threshold, circle_threshold = 165, 0.88
        min_radius = max(1, settings.min_radius - 2)
        max_radius = settings.max_radius + 14
        min_score = max(settings.min_score, settings.recovery_score)
    else:
        search_image = gray
        edge_threshold, circle_threshold = 115, 0.92
        min_radius, max_radius = settings.min_radius, settings.max_radius
        min_score = settings.min_score
    circles = cv2.HoughCircles(
        search_image, cv2.HOUGH_GRADIENT_ALT, dp=1.30, minDist=17,
        param1=edge_threshold, param2=circle_threshold, minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is None:
        return []

    candidates = []
    for cx, cy, radius in circles[0]:
        if cx - radius <= 0 or cy - radius <= 0 or cx + radius >= width or cy + radius >= height:
            continue
        score = circle_score(gray, saturation, (cx, cy), radius, settings)
        if score < min_score:
            score = max(score, small_ball_score(gray, saturation, (cx, cy), radius, settings))
        if score > 0 and score >= min_score:
            box = (round((cx - radius) * scale_x), round((cy - radius) * scale_y),
                   round((cx + radius) * scale_x), round((cy + radius) * scale_y))
            candidates.append(Ball(box, (float(cx * scale_x), float(cy * scale_y)), score,
                                   float(2 * radius * scale_x)))

    selected = []
    for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
        if all(box_iou(candidate.box, item.box) <= 0.40 for item in selected):
            selected.append(candidate)
    return selected


def detect(frame, settings=Settings()):
    height, width = frame.shape[:2]
    scale = min(1.0, 640 / width, 480 / height)
    # DECXIN 的实拍球影偏宽，先压缩横轴，再把框映射回原图。
    working_width = max(1, round(width * scale / settings.aspect))
    working_height = max(1, round(height * scale))
    working = cv2.resize(frame, (working_width, working_height), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(working, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    saturation = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)[:, :, 1]
    scale_x, scale_y = width / working_width, height / working_height
    return (find_balls(gray, saturation, scale_x, scale_y, settings)
            or find_balls(gray, saturation, scale_x, scale_y, settings, recovery=True))
