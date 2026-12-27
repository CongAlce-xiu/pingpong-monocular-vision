"""演示窗口中的透视重标定。支持四排八点拟合和旧版四角标定。"""

from datetime import datetime
from shutil import copy2

import cv2
import numpy as np
from PIL import Image, ImageDraw

from comparison_view import BG, GOLD, MINT, MUTED, PANEL, SIZE, WHITE, label
from traditional_vision.perspective import Calibration, Layout
from traditional_vision.perspective_view import camera_grid


class PlaneSetup:
    fields = ("镜头离桌高度", "中线到单侧", "近排前向距离", "远排前向距离")
    left, top, width, height = 24, 78, 768, 576

    def __init__(self, size, height=None, layout=None):
        layout = layout or Layout(20, 40, 60)
        self.values = ["" if height is None else f"{height:g}", f"{layout.width_cm/2:g}",
                       f"{layout.near_cm:g}", f"{layout.far_cm:g}"]
        self.four_rows = bool(layout.rows_cm)
        if self.four_rows:
            self.fields = (*self.fields[:2], "第一排前向距离", "第二排前向距离", "第三排前向距离", "第四排前向距离")
            self.values[2:] = [f"{v:g}" for v in layout.rows_cm]
        self.size = size
        self.index = 0
        self.replace = True
        self.cal = self.manual = None
        self.notice = ""
        self.scale = min(self.width / size[0], self.height / size[1])
        self.w, self.h = [round(d * self.scale) for d in size]
        self.x = self.left + (self.width - self.w) // 2
        self.y = self.top + (self.height - self.h) // 2

    def mouse(self, event, x, y, flags, param):
        if not self.cal or self.cal.complete:
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            self.manual = None
        if (event == cv2.EVENT_LBUTTONDOWN and self.x <= x < self.x+self.w
                and self.y <= y < self.y+self.h):
            self.manual = [(x-self.x)/self.scale, (y-self.y)/self.scale]
            self.notice = ""

    def configure(self, key):
        if key == 9:
            self.index = (self.index + 1) % len(self.fields)
            self.replace = True
        elif key == 8:
            self.values[self.index] = self.values[self.index][:-1]
            self.replace = False
        elif chr(key) in "0123456789.":
            old = "" if self.replace else self.values[self.index]
            if len(old) < 6 and not (key == 46 and "." in old):
                self.values[self.index] = old + chr(key)
                self.replace = False
        elif key in (10, 13):
            if any(v in ("", ".") for v in self.values):
                raise ValueError("请填写四个尺寸，单位为厘米")
            height, half, *rows = map(float, self.values)
            if height <= 2 or half <= 0 or rows[0] <= 0 or min(np.diff(rows)) <= 0:
                raise ValueError("高度须大于 2，各排距离须递增")
            layout = Layout(half * 2, rows[0], rows[-1], rows_cm=tuple(rows) if self.four_rows else ())
            self.cal = Calibration(self.size, layout)

    def handle(self, key, path):
        self.notice = ""
        if not self.cal:
            self.configure(key)
            return
        c = self.cal
        if key in (ord("u"), ord("U"), 8):
            if self.manual is None:
                c.undo()
            self.manual = None
        elif key in (ord("r"), ord("R")):
            self.cal = self.manual = None
            self.index, self.replace = 0, True
        elif key == 32 and not c.complete:
            if self.manual is not None:
                c._append_point(self.manual)
                self.manual = None
            elif c.stable_center() is not None:
                c.record()
            else:
                raise ValueError("球心还不稳定，可单击球心再按空格")
            print(f"已采集 {len(c.points)}/{len(c.targets)}   {c.prompt()}", flush=True)
        elif key in (10, 13) and c.complete:
            c.plane.height_cm = float(self.values[0])
            if path.is_file():
                backup = path.parent / "calibration_backups"
                backup.mkdir(exist_ok=True)
                copy2(path, backup / f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.json")
            c.plane.save(path, None if self.four_rows else c.points[4])
            print(f"已保存新机位标定 {path}   高度 {c.plane.height_cm:g} cm", flush=True)
            return c.plane

    def render(self, frame, balls):
        c = self.cal
        image = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(image)
        label(draw, (24, 38), "透视变换标定", 27, WHITE, True)
        label(draw, (228, 40), "以镜头正下方为原点，沿桌面量到球的落点", 18, MUTED)
        draw.rounded_rectangle((812, 78, 1256, 654), radius=14, fill=PANEL)
        view = frame.copy()
        if c and c.plane:
            camera_grid(view, c.plane)
        for b in balls:
            cv2.rectangle(view, b.box[:2], b.box[2:], (180, 225, 43), 2)
            cv2.drawMarker(view, tuple(map(round, b.center)), (180, 225, 43), cv2.MARKER_CROSS, 14, 2)
        img = cv2.resize(view, (self.w, self.h))
        image.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (self.x, self.y))
        if not c:
            label(draw, (840, 119), "新机位尺寸", 24, WHITE, True)
            label(draw, (840, 168), "Tab 切换输入项，直接键入新数值", 18, MUTED)
            for i, title in enumerate(self.fields):
                y = 216 + (49 if self.four_rows else 69)*i
                color = MINT if i == self.index else WHITE
                label(draw, (840, y), title, 20, color)
                label(draw, (1162, y), self.values[i] or "待填", 23, color, True, "rm")
                label(draw, (1176, y), "cm", 18, MUTED)
                if i == self.index:
                    draw.line((1060, y+22, 1164, y+22), color, 2)
            label(draw, (840, 514), "每排先左后右，先确认近排能看清球心" if self.four_rows
                  else "先确认近、远两排的左右角都在画面内", 17, MUTED)
            label(draw, (840, 606), "Enter  开始标定", 21, MINT, True)
            keys = "Tab   下一项        退格   修改        Esc   取消        Q   退出"
        else:
            i = len(c.points)
            for j, (u, v) in enumerate(c.points + ([self.manual] if self.manual else [])):
                x, y = self.x + u*self.scale, self.y + v*self.scale
                color = GOLD if j == i else MINT
                draw.ellipse((x-10, y-10, x+10, y+10), fill=color)
                label(draw, (x, y), str(j+1), 14, BG, True, "mm")
            label(draw, (840, 118), f"机位高度 {self.values[0]} cm    ·    桌面俯视示意", 18, MUTED)
            draw.rectangle((908, 185, 1160, 335), outline=MUTED, width=2)
            positions = [(908,335),(1160,335),(1160,185),(908,185),(1034,260)]
            if self.four_rows:
                positions = []
                for row, cm in enumerate(c.layout.rows_cm):
                    y = 335 - 50 * row
                    positions.extend([(908,y), (1160,y)])
                    draw.line((908,y,1160,y), MUTED)
                    draw.rectangle((987,y-14,1081,y+14), fill=PANEL)
                    label(draw, (1034,y), f"{cm:g} cm", 17, WHITE, anchor="mm")
            for j, (x, y) in enumerate(positions):
                color = MINT if j < i else GOLD if j == i else MUTED
                draw.ellipse((x-16,y-16,x+16,y+16), fill=color)
                label(draw, (x, y), str(j+1), 18, BG, True, "mm")
            label(draw, (1034, 370), "↑   镜头朝向", 17, WHITE, anchor="mm")
            if self.four_rows and c.complete:
                worst = int(np.argmax(c.plane.errors))
                label(draw, (840, 424), f"八点拟合 RMSE   {c.plane.rmse:.2f} cm", 22, MINT, True)
                label(draw, (840, 474), f"最大残差   第 {worst+1} 点   {c.plane.errors[worst]:.2f} cm", 19)
                action = "Enter  保存并进入测距"
            elif c.check:
                x,y,error = c.check
                label(draw, (840, 424), f"中心位置误差   {error:.2f} cm", 23, GOLD if error > 3 else MINT, True)
                label(draw, (840, 474), f"实测   X {x:+.1f}     Y {y:.1f} cm", 20)
                action = "误差偏大，建议重测" if error > 3 else "Enter  保存并进入测距"
            else:
                x,y = c.targets[i]
                label(draw, (840, 424), f"{i+1} / {len(c.targets)}    {c.names[i]}", 23, GOLD, True)
                side = "中线" if not x else ("向左" if x < 0 else "向右") + f" {abs(x):g} cm"
                label(draw, (840, 474), f"向前 {y:g} cm     {side}", 22)
                if self.manual is not None:
                    action = "已手动选点，空格确认"
                elif c.stable_center() is not None:
                    action = "球心稳定，空格确认"
                else:
                    action = "等待一颗球静止，或单击球心"
            label(draw, (840, 606), action, 20, MINT)
            keys = "空格   采点       右键   取消手选       U   撤销       R   重设尺寸       Enter   保存       Esc   取消       Q   退出"
        label(draw, (840, 557), self.notice[:22], 17, GOLD)
        label(draw, (24, 687), keys, 17, MUTED)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def calibrate(window, camera, detector, path, height, layout):
    state = None
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("标定时取帧失败")
            if state is None:
                state = PlaneSetup(frame.shape[1::-1], height, layout)
                cv2.setMouseCallback(window, state.mouse)
            if state.size != frame.shape[1::-1]:
                raise RuntimeError("标定期间分辨率变化，请重新标定")
            balls = detector(frame)
            if state.cal:
                # 近排若被画面边缘截断，检测框中心可能偏离实际球心。
                clipped = any(min(b.box[:2]) <= 0 or b.box[2] >= state.size[0]-1
                              or b.box[3] >= state.size[1]-1 for b in balls)
                state.cal.observe([] if clipped else balls)
            cv2.imshow(window, state.render(frame, balls))
            key = cv2.waitKey(1) & 255
            if key in (81, 113) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return "quit"
            if key == 27:
                return None
            if key == 255:
                continue
            try:
                result = state.handle(key, path)
                if result:
                    return result
            except (OSError, ValueError) as exc:
                state.notice = str(exc)
    finally:
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.setMouseCallback(window, lambda *args: None)
