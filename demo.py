"""录屏演示入口。1 同帧检测对比，2 在同一个 YOLO 框上比较两种水平距离。"""

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from comparison_view import SIZE, preview, render
from plane_setup import calibrate
from pingpong import CODE, WHITE_WEIGHTS, load_yolo_detector
from traditional_vision.detector import Settings, detect
from traditional_vision.diameter import DIAMETER_FILE, DiameterMeter
from traditional_vision.perspective import DEFAULT_PATH, FOUR_ROWS, BallPlane, Layout
from traditional_vision.preview import camera_index, read_image, save_capture, timed_detection


WINDOW = "Ping-pong | 1 Detection | 2 Distance | S Snapshot | R Record | Q Exit"
OUTPUT = CODE / "demo_output"
REPLAY_PLANE = DEFAULT_PATH.parent / "calibration_backups" / "ball_plane_21cm_20261213_102447.json"


@dataclass
class Sample:
    frame: np.ndarray
    mode: int
    yolo: tuple
    traditional: tuple | None = None
    plane: BallPlane | None = None
    meter: DiameterMeter | None = None

    def __post_init__(self):
        # 多个目标时不静默挑选距离最近的球，避免两栏比较到不同目标。
        balls = self.yolo[0]
        self.ball = balls[0] if len(balls) == 1 else None
        self.xyz = self.plane.measure(self.ball.center) if self.plane and self.ball else None
        self.reading = self.meter.read(self.ball, "YOLO") if self.meter and self.ball else None
        self.plane_d = self.xyz[2] if self.xyz else None
        self.size_d = self.reading.distance if self.reading else None

    def save(self, folder, clean, source, reference):
        if self.mode == 1:
            columns = ("source", "method", "count", "detection_ms", "boxes_xyxy")
            rows = [(source, method, len(balls), round(ms, 3), str([b.box for b in balls]))
                    for method, (balls, ms) in (("Traditional", self.traditional), ("YOLOv8n", self.yolo))]
        else:
            columns = ("source", "method", "status", "distance_cm", "reference_cm", "absolute_error_cm",
                       "cx_px", "cy_px", "width_px")
            center = self.ball.center if self.ball else (None, None)
            width = self.reading.width if self.reading else None
            no_target = "multiple" if self.yolo[0] else "no_detection"
            plane_status = ("in" if self.xyz else "out") if self.plane else "no_plane"
            rows = []
            for name, d, status in (("Plane", self.plane_d, plane_status),
                                    ("Diameter", self.size_d, self.reading.status if self.reading else "no_meter")):
                error = abs(d-reference) if d is not None and reference is not None else None
                values = [round(n, 3) if n is not None else "" for n in (d, reference, error, *center, width)]
                rows.append((source, name, status if self.ball else no_target, *values))
        return save_capture(folder, self.frame, clean, rows=rows, columns=columns)


class Recorder:
    """按墙钟时间重复或丢弃画帧，避免推理帧率波动导致回放变速。"""

    fps = 20

    def __init__(self, directory, first, now):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f.mp4")
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, SIZE)
        if not self.writer.isOpened():
            raise OSError("无法启动 MP4 编码器")
        self.start = now
        self.last = first
        self.count = 0
        self.update(first, now)

    def update(self, current, now):
        total = 1 + int((now - self.start) * self.fps)
        while self.count < total:
            self.count += 1
            self.writer.write(current if self.count == total else self.last)
        self.last = current

    def close(self):
        self.writer.release()
        print(f"录像已保存  {self.path}", flush=True)


def replay_paths():
    # 自采测试图来自不同机位，只作检测回放，不套用实验桌面的透视参数。
    return sorted((CODE / "captures").glob("*/original.png"))


def run(args):
    cv2.setNumThreads(2)
    plane = BallPlane.load(args.plane) if args.plane.is_file() else None
    yolo, _ = load_yolo_detector(args.weights)
    warmup = np.zeros((480, 640, 3), np.uint8)
    yolo(warmup)
    detect(warmup)
    camera = None
    if not args.replay:
        try:
            index = camera_index(args.camera)
        except ValueError as exc:
            print(exc, flush=True)
        else:
            camera = cv2.VideoCapture(index)
            if not camera.isOpened():
                camera.release()
                camera = None
    files = replay_paths()
    replay = camera is None
    setup_requested = getattr(args, "calibrate", False)
    initial_layout = Layout(*args.layout_cm) if getattr(args, "layout_cm", None) else None
    if replay and setup_requested:
        raise RuntimeError("重新标定需要实时摄像头，请接好 DECXIN 并关闭占用摄像头的其他窗口")
    if replay and not files:
        raise RuntimeError("摄像头不可用且未找到实拍回放样本")
    if replay and args.plane == DEFAULT_PATH:
        plane = BallPlane.load(REPLAY_PLANE) if REPLAY_PLANE.is_file() else None
    height = args.height_cm if args.height_cm is not None else (plane.height_cm if plane else None)
    print("实拍图片回放，按 A / D 换图" if replay else f"实时输入  {args.camera}", flush=True)
    mode, page = 1, 0
    paused, reference, editing = False, None, None
    message, until = "", 0
    recorder = sample = frame = meter = meter_size = None
    dirty = True
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, *SIZE)
        while True:
            if setup_requested:
                setup_requested = False
                layout = initial_layout or (plane.layout if plane and plane.layout.rows_cm else FOUR_ROWS)
                result = calibrate(WINDOW, camera, yolo, args.plane, height, layout)
                initial_layout = None
                if result == "quit":
                    break
                if result:
                    plane, height = result, result.height_cm
                    mode = 2
                    message = "新机位已保存"
                else:
                    mode = 1
                    message = "已取消，未改标定"
                until = perf_counter() + 3
                paused, dirty = False, True
                frame = sample = meter = meter_size = reference = None
            if replay:
                if frame is None:
                    frame = read_image(files[page])
                source = f"实拍回放    {page+1} / {len(files)}"
                origin = files[page].parent.name
            else:
                ok, new_frame = camera.read()
                if not ok:
                    raise RuntimeError("摄像头取帧失败，请检查连接")
                if not paused:
                    frame, sample, dirty = new_frame, None, True
                source = f"实时画面    ·    {args.camera}"
                origin = args.camera
            if dirty:
                if sample is None or sample.mode != mode:
                    size = frame.shape[1::-1]
                    active_plane = plane if plane and plane.size == size else None
                    if mode == 2 and meter_size != size:
                        meter_size = size
                        try:
                            meter = DiameterMeter(size, height or 21.0, Settings().aspect,
                                                  args.diameter_file, active_plane)
                        except (OSError, ValueError) as exc:
                            print(f"直径标定无法读取，已禁用直径法  {exc}", flush=True)
                            meter = None
                    result = sample.yolo if sample is not None else timed_detection(frame, yolo)
                    traditional = timed_detection(frame, detect) if mode == 1 else None
                    sample = Sample(frame, mode, result, traditional, active_plane if mode == 2 else None,
                                    meter if mode == 2 else None)
                clean = render(sample, source, reference)
                dirty = False

            now = perf_counter()
            if recorder:
                recorder.update(clean, now)
            screen = preview(clean, mode, replay, paused, bool(recorder), editing,
                             message if now < until else "", reference)
            cv2.imshow(WINDOW, screen)
            key = cv2.waitKey(20 if replay else 1) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 255:
                continue
            ch = chr(key).lower()
            if ch == "q":
                break
            if editing is not None:
                if key == 27:
                    editing = None
                elif key == 8:
                    editing = editing[:-1]
                elif key in (10, 13):
                    if not editing or (editing != "." and 0 < float(editing) < 1000):
                        reference = float(editing) if editing else None
                        editing, dirty = None, True
                    else:
                        message, until = "请输入有效距离", now + 2
                elif len(editing) < 6 and (ch in "0123456789" or (ch == "." and "." not in editing)):
                    editing += ch
                continue
            if key == 27:
                break
            if ch == "p" and not replay:
                if recorder:
                    message, until = "请先按 R 停止录像", now + 2
                else:
                    setup_requested = True
            elif ch in ("1", "2"):
                mode, dirty = int(ch), True
                if mode == 1:
                    reference = None
            elif ch == "g" and mode == 2:
                editing = ""
            elif key == 32 and not replay:
                paused = not paused
            elif ch in ("a", "d") and replay:
                page = (page + (1 if ch == "d" else -1)) % len(files)
                sample = frame = reference = None
                dirty = True
            elif ch in ("s", "r"):
                try:
                    if ch == "s":
                        path = sample.save(args.output_dir, clean, origin, reference)
                        print(f"截图已保存  {path}", flush=True)
                        message = "截图已保存"
                    elif recorder:
                        recorder.close()
                        recorder = None
                        message = "录像已保存"
                    else:
                        recorder = Recorder(args.output_dir, clean, perf_counter())
                        message = ""
                except (OSError, cv2.error) as exc:
                    message = "保存失败"
                    print(exc, flush=True)
                until = perf_counter() + 2
    finally:
        if recorder:
            recorder.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="DECXIN")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--height-cm", type=float, help="默认使用透视标定时记录的高度，旧版使用 21 cm")
    parser.add_argument("--calibrate", action="store_true", help="打开实时透视标定，按 P 可再次进入")
    parser.add_argument("--layout-cm", type=float, nargs=3, metavar=("WIDTH", "NEAR", "FAR"),
                        help="首次标定的默认总宽、近排、远排，均为厘米")
    parser.add_argument("--weights", type=Path, default=WHITE_WEIGHTS)
    parser.add_argument("--plane", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--diameter-file", type=Path, default=DIAMETER_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.height_cm is not None and (not np.isfinite(args.height_cm) or args.height_cm <= 2):
        parser.error("镜头高度须大于球半径 2 cm")
    try:
        run(args)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        raise SystemExit(f"演示无法运行  {exc}") from exc


if __name__ == "__main__":
    main()
