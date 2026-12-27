"""将透视网格画回原图，右侧按真实比例显示俯视坐标。"""

import cv2
import numpy as np


WHITE = (245, 246, 244)
GRAY = (177, 167, 157)
CYAN = (235, 202, 71)
GREEN = (92, 228, 119)
GOLD = (52, 197, 255)
INK = (34, 28, 23)


def text(img, label, xy, color=WHITE, scale=0.49):
    cv2.putText(img, label, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def dot(img, point, label, color):
    cv2.circle(img, point, 10, color, -1, cv2.LINE_AA)
    text(img, str(label), (point[0] - 5, point[1] + 5), INK, 0.45)


def camera_grid(view, plane):
    # 球心所在的平面与地面平行。只投影网格顶点，不拉伸原图去找圆。
    a, b, c, d = np.asarray(plane.layout.targets[:4])
    lines = []
    for t in np.linspace(0, 1, 5):
        # 在每对相对边上分别插值，兼容近窄远宽的标定区。
        lines.append([a + t * (b - a), d + t * (c - d)])
        if not plane.layout.rows_cm:
            lines.append([a + t * (d - a), b + t * (c - b)])
    for y in plane.layout.rows_cm:
        lines.append([(a[0], y), (b[0], y)])
    pixels = cv2.perspectiveTransform(np.float32(lines), plane.inverse)
    cv2.polylines(view, list(np.rint(pixels).astype(np.int32)), False, CYAN, 1, cv2.LINE_AA)


def draw_multi(view, panel, multi, sampling):
    """多点标定时隐藏旧距离，避免将已有估计当成尺量参考值。"""
    h, w = view.shape[:2]
    for fraction in (0.35, 0.65):
        x = round(w * fraction)
        for y in range(37, h, 18):
            cv2.line(view, (x, y), (x, y + 7), CYAN, 1, cv2.LINE_AA)
    n = len(multi.steps)
    text(panel, "DIAMETER CALIBRATION", (17, 34), CYAN, 0.67)
    text(panel, f"{n} / 4", (333, 34), WHITE, 0.55)
    cv2.line(panel, (50, 72), (350, 72), GRAY)
    for i, cm in enumerate(multi.distances):
        x = 50 + i * 100
        tint = GREEN if i < n else GOLD if i == n else GRAY
        dot(panel, (x, 72), i + 1, tint)
        text(panel, f"{cm:g} cm", (x - 26, 106), tint)
    cv2.line(panel, (17, 123), (387, 123), (85, 70, 60))

    if multi.complete:
        text(panel, f"Check at {multi.distances[-1]:g} cm   /   absolute error", (17, 158), WHITE, 0.56)
        text(panel, "Single", (155, 200), GRAY)
        text(panel, "Multi", (245, 200), GRAY)
        text(panel, "Result", (328, 200), GRAY)
        for i, name in enumerate(multi.methods):
            y = 235 + 38 * i
            text(panel, name, (17, y))
            result = multi.results.get(name)
            if not result:
                text(panel, "Missing samples", (155, y), GOLD)
                continue
            for x, field in ((155, "single_error_cm"), (245, "check_error_cm")):
                value = result[field]
                text(panel, "--" if value is None else f"{value:.2f}", (x, y))
            ok = result["passed"]
            text(panel, "OK" if ok else "Fail", (328, y), GREEN if ok else GOLD)
        text(panel, "Errors in cm. Only OK rows will be saved.", (17, 320), GRAY, 0.46)
        can_save = any(r["passed"] for r in multi.results.values())
        action = "ENTER   Save calibration" if can_save else "U   Repeat check or earlier point"
    else:
        stage = "CHECK" if n == 3 else "POINT"
        text(panel, f"{stage} {n+1}    /    {multi.distances[n]:g} cm", (17, 164), GOLD, 0.78)
        text(panel, "Place one ball on the center line.", (17, 199))
        text(panel, "Measure from directly below the lens.", (17, 225), GRAY)
        for i, name in enumerate(multi.methods):
            y = 267 + i * 35
            text(panel, name, (17, y))
            for j in range(4):
                x = 153 + j * 60
                if j < n:
                    ok = name in multi.steps[j]
                    text(panel, "OK" if ok else "Miss", (x, y), GREEN if ok else GOLD)
                elif j == n and sampling:
                    text(panel, str(len(sampling.samples[name])), (x, y), CYAN)
                else:
                    text(panel, "--", (x, y), GRAY)
        action = (f"Hold still   {sampling.count} / {sampling.frames}" if sampling
                  else "SPACE   Capture point")
    text(panel, multi.message, (17, 357), GOLD, 0.51)
    cv2.line(panel, (17, 377), (387, 377), (85, 70, 60))
    text(panel, action, (17, 412), CYAN, 0.62)
    text(panel, "U   Undo         M   Cancel         Q   Exit", (17, 452), GRAY)
    padded = cv2.copyMakeBorder(view, 0, len(panel) - h, 0, 0, cv2.BORDER_CONSTANT, value=INK)
    return np.hstack((padded, panel))


def draw_diameter(view, balls, plane, method, meter, *, reference=None, sampling=None, notice="",
                  filtered=None, multi=None):
    """将两种算法的水平距离并列，和光轴深度 Z 区分开。"""
    height, width = view.shape[:2]
    panel = np.full((max(480, height), 405, 3), INK, np.uint8)
    if multi:
        return draw_multi(view, panel, multi, sampling)
    if plane:
        camera_grid(view, plane)
    status, focal = meter.source(method)
    badge, color = {"estimated": ("EST", GOLD), "calibrated": ("CAL", GREEN),
                    "uncalibrated": ("NO CAL", GOLD)}[status]
    text(panel, "40 mm BALL   /   " + method, (16, 32), CYAN, 0.66)
    text(panel, badge, (307, 32), color, 0.62)
    fx = f"{focal:.1f}" if focal else "--"
    text(panel, f"fx {fx} px     Camera height {meter.height:g} cm", (16, 62), GRAY)
    if filtered is None:
        text(panel, "Horizontal distance (cm)", (16, 107), WHITE, 0.62)
        columns = (16, 61, 150, 228, 319)
        headings = ("ID", "px", "Z", "Plane D", "Size D")
        colors = (WHITE, WHITE, WHITE, WHITE, color)
    else:
        text(panel, "Distance (cm)", (14, 107), WHITE, 0.51)
        text(panel, "Plane D", (186, 107), CYAN, 0.54)
        text(panel, "Size D", (310, 107), color, 0.54)
        columns = (14, 46, 104, 164, 223, 285, 345)
        headings = ("ID", "px", "Z", "Raw", "Filt", "Raw", "Filt")
        colors = (WHITE, WHITE, WHITE, GRAY, CYAN, GRAY, color)
        for x in (154, 275):
            cv2.line(panel, (x, 87), (x, 146), (85, 70, 60))
    for x, heading in zip(columns, headings):
        text(panel, heading, (x, 140), GRAY)
    cv2.line(panel, (16, 155), (388, 155), (85, 70, 60))
    if not balls:
        text(panel, "No ball detected", (16, 188), GRAY)

    def fmt(value):
        return "--" if value is None else f"{value:.1f}"

    for i, ball in enumerate(balls, 1):
        reading = meter.read(ball, method)
        measured = plane.measure(ball.center) if plane else None
        plane_d = fmt(measured[2]) if measured else ("OUT" if plane else "--")
        distance = reading.distance
        values = (str(i), fmt(reading.width), fmt(reading.depth), plane_d)
        if filtered is not None:
            f = filtered[i - 1]
            values += (fmt(f.plane_xyz[2]) if f.plane_xyz else "--", fmt(reading.distance))
            distance = f.size_d
        values += (fmt(distance),)
        row = 158 + 28 * i
        x1, y1, x2, y2 = ball.box
        dot(view, (min(width - 11, x2 + 12), max(11, y1)), i, CYAN)
        if row <= len(panel) - 166:
            for x, value, tint in zip(columns, values, colors):
                text(panel, value, (x, row), tint, 0.48 if filtered is not None else 0.54)
        if distance is not None:
            label = f"{badge} {distance:.1f} cm"
            text(view, label, (min(x1, width - 126), min(height - 4, y2 + 19)), color)

    bottom = len(panel) - 146
    cv2.line(panel, (16, bottom), (388, bottom), (85, 70, 60))
    text(panel, "Z = optical depth (cm)", (16, bottom + 25), GRAY)
    if sampling:
        text(panel, f"Hold still    {sampling.count}/{sampling.frames}", (16, bottom + 60), GOLD, 0.62)
        counts = "    ".join(f"{name}: {len(pts)}" for name, pts in sampling.samples.items())
        text(panel, counts, (16, bottom + 95))
    else:
        if status == "estimated":
            text(panel, "EST: initial estimate only", (16, bottom + 52), GOLD)
        elif status == "calibrated":
            profile = meter.profiles[method]
            if "points" in profile:
                label = f"CAL: 3 points   Check error {profile['check_error_cm']:.2f} cm"
            else:
                label = f"CAL: ruler reference {profile['reference_cm']:g} cm"
            text(panel, label, (16, bottom + 52), GREEN)
        else:
            text(panel, "Need ruler calibration", (16, bottom + 52), GOLD)
        if reference is not None:
            text(panel, f"M: multi-point     C: single {reference:g} cm", (16, bottom + 87), CYAN, 0.54)
        text(panel, notice, (16, bottom + 120), WHITE)
    padded = cv2.copyMakeBorder(view, 0, len(panel) - height, 0, 0, cv2.BORDER_CONSTANT, value=INK)
    return np.hstack((padded, panel))


def draw_plane(view, balls, plane, calibration=None, *, filtered=None):
    height, width = view.shape[:2]
    panel = np.full((max(480, height), 330, 3), INK, np.uint8)
    layout = calibration.layout if calibration else plane.layout
    scale = min(236 / max(layout.width_cm, layout.near_width_cm), 220 / layout.far_cm)

    def map_point(x, y):
        return round(165 + x * scale), round(285 - y * scale)

    text(panel, "CALIBRATION" if calibration else "TOP VIEW", (17, 28), CYAN, 0.62)
    text(panel, "cm", (281, 28), GRAY)
    corners = [map_point(x, y) for x, y in layout.targets]
    boundary = np.int32(corners[:4])
    cv2.fillConvexPoly(panel, boundary, (61, 52, 38))
    cv2.polylines(panel, [boundary], True, CYAN, 1, cv2.LINE_AA)
    origin = map_point(0, 0)
    cv2.arrowedLine(panel, origin, (165, 42), GRAY, 1, cv2.LINE_AA, tipLength=0.03)
    cv2.arrowedLine(panel, (47, 285), (290, 285), GRAY, 1, cv2.LINE_AA, tipLength=0.03)
    cv2.circle(panel, origin, 4, WHITE, -1)
    text(panel, "+Y", (177, 50), GRAY)
    text(panel, "+X", (291, 290), GRAY)
    text(panel, "0", (159, 305), GRAY)
    for k in (0, 3):
        text(panel, f"{layout.targets[k][1]:g}", (6, corners[k][1] + 5), GRAY, 0.43)
    cv2.line(panel, (14, 315), (315, 315), (85, 70, 60))

    if calibration:
        i = len(calibration.points)
        for j, point in enumerate(corners):
            dot(panel, point, j + 1, GREEN if j < i else GOLD if j == i else GRAY)
        for j, p in enumerate(calibration.points):
            dot(view, tuple(map(round, p)), j + 1, GREEN)
        if calibration.check is None:
            x, y = layout.targets[i]
            text(panel, f"Point {i+1}/5     X {x:+g}    Y {y:g}", (15, 346), GOLD, 0.57)
            ready = calibration.stable_center() is not None
            message = "Ready  /  SPACE to record" if ready else "Hold one ball still"
            text(panel, message, (15, 384), GREEN if ready else WHITE)
            text(panel, f"Samples: {len(calibration.recent_points)}/{calibration.samples}", (15, 413), GRAY)
        else:
            x, y, error = calibration.check
            text(panel, f"Center error   {error:.1f} cm", (15, 346), GOLD, 0.6)
            text(panel, f"X {x:+.1f}      Y {y:.1f}", (15, 380))
            text(panel, "ENTER to save & measure", (15, 414), GREEN)
        text(panel, "U  Undo      R  Reset      Q  Quit", (15, 459), GRAY)
    else:
        camera_grid(view, plane)
        readings = []
        for index, ball in enumerate(balls):
            xyz = plane.measure(ball.center)
            x1, y1, x2, y2 = ball.box
            if xyz is None:
                text(view, "OUT", (x1, min(height - 3, y2 + 18)), GOLD)
            else:
                display = filtered[index].plane_xyz if filtered is not None else xyz
                readings.append((display, ball, xyz[2]))
        columns = (17, 70, 154, 240)
        headings = ("ID", "X", "Y", "D")
        if filtered is not None:
            columns = (15, 53, 120, 181, 253)
            headings = ("ID", "X", "Y", "D raw", "D filt")
        for pos, name in zip(columns, headings):
            text(panel, name, (pos, 341), GRAY)
        if not readings:
            text(panel, "No ball in calibrated area", (15, 386), GRAY)
        for i, ((x, y, distance), ball, raw) in enumerate(sorted(readings, key=lambda r: r[0][2]), 1):
            color = GOLD if i == 1 else GREEN
            dot(panel, map_point(x, y), i, color)
            x1, y1, x2, y2 = ball.box
            dot(view, (min(width - 11, x2 + 12), max(11, y1)), i, color)
            row = 344 + i * 25
            if row < len(panel) - 3:
                values = (str(i), f"{x:+.1f}", f"{y:.1f}", f"{raw:.1f}")
                if filtered is not None:
                    values += (f"{distance:.1f}",)
                for pos, value in zip(columns, values):
                    text(panel, value, (pos, row), color, 0.51)
    padded = cv2.copyMakeBorder(view, 0, len(panel) - height, 0, 0, cv2.BORDER_CONSTANT, value=INK)
    return np.hstack((padded, panel))
