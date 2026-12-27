"""同一帧的两组实验展示，画幅 1280×720。操作提示只画在预览副本上。"""

from functools import lru_cache
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from traditional_vision.perspective_view import camera_grid


SIZE = (1280, 720)
BG, PANEL = "#0B121D", "#172332"
WHITE, MUTED = "#F2F7FC", "#B0C0D1"
MINT, GOLD = "#55E5C2", "#FFC365"
COLORS = (MINT, GOLD)
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


@lru_cache(maxsize=24)
def font(size, bold=False):
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    return ImageFont.truetype(str(FONTS / name), size)


def label(draw, pos, value, size=18, color=WHITE, bold=False, anchor="lm"):
    draw.text(pos, value, font=font(size, bold), fill=color, anchor=anchor)


def camera_image(frame, balls, color, mode, plane):
    view = frame.copy()
    if mode == "plane" and plane:
        camera_grid(view, plane)
    h, w = frame.shape[:2]
    scale = min(600 / w, 450 / h)
    width, height = round(w * scale), round(h * scale)
    x, y = (600 - width) // 2, (450 - height) // 2
    img = Image.new("RGB", (600, 450), BG)
    resized = cv2.resize(view, (width, height), interpolation=cv2.INTER_AREA)
    img.paste(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), (x, y))
    draw = ImageDraw.Draw(img)
    for ball in balls:
        x1, y1, x2, y2 = [round(n * scale) + offset for n, offset in zip(ball.box, (x, y, x, y))]
        cx, cy = round(ball.center[0] * scale) + x, round(ball.center[1] * scale) + y
        if mode == "detect":
            draw.rectangle((x1-1, y1-1, x2+1, y2+1), outline=BG, width=4)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        if mode == "size":
            draw.ellipse((x1, y1, x2, y2), outline=color, width=2)
            for ink, thickness in ((BG, 5), (color, 3)):
                draw.line((x1, cy, x2, cy), ink, thickness)
                for u in (x1, x2):
                    draw.line((u, cy-6, u, cy+6), ink, thickness)
        else:
            for ink, thickness in ((BG, 5), (color, 3)):
                draw.line((cx-7, cy, cx+7, cy), ink, thickness)
                draw.line((cx, cy-7, cx, cy+7), ink, thickness)
    return img


def panel(image, index, title, detail, photo, value, note, unit=""):
    draw = ImageDraw.Draw(image)
    x = 28 + 624 * index
    color = COLORS[index]
    draw.rounded_rectangle((x, 87, x+599, 660), radius=14, fill=PANEL)
    draw.rounded_rectangle((x+19, 106, x+24, 128), radius=2, fill=color)
    label(draw, (x+36, 116), title, 23, WHITE, True)
    label(draw, (x+581, 116), detail, 17, MUTED, anchor="rm")
    image.paste(photo, (x, 145))
    label(draw, (x+18, 626), value, 34 if unit else 22, color, True)
    if unit:
        offset = draw.textlength(value, font=font(34, True))
        label(draw, (x+28+offset, 630), unit, 19, color)
    label(draw, (x+581, 627), note, 19, WHITE, anchor="rm")


def render(sample, source, reference=None):
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)
    distance = sample.mode == 2
    title = "单目测距对比" if distance else "乒乓球检测对比"
    tag = "同一 YOLO 检测框 · 桌面水平距离" if distance else "同一帧输入 · 独立检测"
    label(draw, (28, 41), f"0{sample.mode}", 29, MINT, True)
    draw.line((78, 27, 78, 57), "#44566B", 2)
    label(draw, (97, 41), title, 29, WHITE, True)
    label(draw, (329, 43), tag, 17, MUTED)
    label(draw, (1251, 42), source, 18, MUTED, anchor="rm")
    frame = sample.frame
    if not distance:
        for i, (name, desc, detection) in enumerate((
            ("传统算法", "霍夫圆 + HSV 筛选", sample.traditional),
            ("YOLOv8n", "白色乒乓球模型", sample.yolo),
        )):
            balls, ms = detection
            photo = camera_image(frame, balls, COLORS[i], "detect", None)
            panel(image, i, name, desc, photo, str(len(balls)), f"检测耗时   {ms:.1f} ms", "个检出目标")
        caption = f"原图 {frame.shape[1]} × {frame.shape[0]}     ·     单帧检测耗时不含采集、绘制与写盘"
    else:
        target = [sample.ball] if sample.ball else []
        xyz, reading = sample.xyz, sample.reading
        xy = f"X {xyz[0]:+.1f}    Y {xyz[1]:.1f} cm" if xyz else "球心映射"
        width = f"球宽 {reading.width:.1f} px" if reading else "标准球直径 40 mm"
        status = sample.meter.source("YOLO")[0] if sample.meter else "uncalibrated"
        badge = {"estimated": "粗估 · 未尺量标定", "calibrated": "已尺量标定", "uncalibrated": "未标定"}[status]
        if not sample.meter:
            badge = "标定文件不匹配"
        for i, (title, detail, mode, d) in enumerate((
            ("透视变换法", xy, "plane", sample.plane_d),
            ("已知球直径法", width + "   /   " + badge, "size", sample.size_d),
        )):
            photo = camera_image(frame, target, COLORS[i], mode, sample.plane)
            if d is not None:
                note = "水平距离" if reference is None else f"绝对误差   {abs(d-reference):.1f} cm"
                panel(image, i, title, detail, photo, f"{d:.1f}", note, "cm")
            else:
                if not target:
                    reason = "未检出乒乓球" if not sample.yolo[0] else "请只保留一个待测球"
                elif i == 0:
                    reason = "球心超出标定区" if sample.plane else "无匹配的透视标定"
                else:
                    reason = {"clipped": "球框触及画面边缘", "bad_shape": "球框尺寸异常",
                              "bad_geometry": "请检查高度和标定参数"}.get(
                                  reading.status if reading else "", "请先标定直径法")
                panel(image, i, title, detail, photo, reason, "暂无读数")
        caption = ("尺量距离未填写" if reference is None else f"尺量距离   {reference:g} cm")
        caption += "     ·     单帧测量，距离从镜头正下方量至球的落点"
    label(draw, (640, 688), caption, 17, MUTED, anchor="mm")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def preview(clean, mode, replay, paused, recording, editing, message, reference):
    screen = clean.copy()
    strip = Image.new("RGB", (1280, 58), BG)
    draw = ImageDraw.Draw(strip)
    actions = ["1 检测", "2 测距", "A / D 换图" if replay else ("空格 继续" if paused else "空格 暂停")]
    if not replay:
        actions.append("P 标定")
    if mode == 2:
        actions.append("G 尺量" + (f" {reference:g} cm" if reference is not None else ""))
    actions.extend(("S 截图", "R 停止录制" if recording else "R 录像", "Q 退出"))
    if editing is not None:
        line = f"尺量距离    {editing or '_'}  cm        回车确认    留空回车清除    Esc 取消"
    else:
        line = "      ".join(actions)
    label(draw, (28, 28), line, 17, WHITE if editing is not None else MUTED)
    states = [message, "已暂停" if paused else "", "● 录制中" if recording else ""]
    label(draw, (1252, 28), "    ".join(s for s in states if s), 17,
          "#FF8686" if recording else MINT, anchor="rm")
    screen[662:] = cv2.cvtColor(np.asarray(strip), cv2.COLOR_RGB2BGR)
    return screen
