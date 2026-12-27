"""用传统算法检测白色乒乓球，可选球心平面标定和透视测距。"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .detector import Settings, detect
    from .diameter import DiameterCalibration, DiameterMeter, MultiCalibration
    from .distance_filter import DistanceTracker
    from .perspective import BallPlane, Calibration, DEFAULT_PATH, Layout
    from .perspective_view import draw_diameter, draw_plane
else:
    from detector import Settings, detect
    from diameter import DiameterCalibration, DiameterMeter, MultiCalibration
    from distance_filter import DistanceTracker
    from perspective import BallPlane, Calibration, DEFAULT_PATH, Layout
    from perspective_view import draw_diameter, draw_plane


WINDOW = "Traditional ping-pong detection"
MEASURE_COLUMNS = ("method", "status", "cx_px", "cy_px", "score", "x_cm", "y_cm", "d_cm")
SIZE_COLUMNS = ("size_status", "width_px", "focal_px", "z_cm", "size_d_cm")
FILTER_COLUMNS = ("track_id", "filtered_d_cm", "filtered_size_d_cm")


def read_image(path):
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"无法读取图片：{path}")
    return frame


def write_image(path, frame):
    ok, encoded = cv2.imencode(path.suffix, frame)
    if not ok:
        raise OSError(f"无法编码图片：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(path)


def save_capture(directory, original, annotated, calibration=None, *, comparison=None, rows=None,
                 columns=MEASURE_COLUMNS):
    directory.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = directory / name
    with TemporaryDirectory(prefix=".capture_", dir=directory) as temporary:
        pair = Path(temporary) / name
        write_image(pair / "original.png", original)
        write_image(pair / "detected.png", annotated)
        if calibration and calibration.points:
            calibration.save_progress(pair / "progress.json")
        if comparison is not None:
            write_image(pair / "comparison.png", comparison)
        if rows is not None:
            with (pair / "measurements.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                writer.writerows(rows)
        pair.rename(destination)
    return destination


def draw_detections(frame, balls, elapsed_ms, method="Traditional", filter_on=None):
    view = frame.copy()
    for ball in balls:
        x1, y1, x2, y2 = ball.box
        center = tuple(map(round, ball.center))
        cv2.rectangle(view, (x1, y1), (x2, y2), (45, 230, 45), 2)
        cv2.drawMarker(view, center, (45, 230, 45), cv2.MARKER_CROSS, 11, 2)
        cv2.putText(view, f"{ball.score:.2f}", (x1, max(17, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.49, (45, 230, 45), 1, cv2.LINE_AA)
    status = f"{method}    Balls: {len(balls)}    {elapsed_ms:.1f} ms"
    if filter_on is not None:
        status += "    [F] Filter " + ("ON" if filter_on else "OFF")
    label_width = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)[0][0]
    cv2.rectangle(view, (0, 0), (label_width + 14, 27), (24, 24, 24), -1)
    cv2.putText(view, status, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def timed_detection(frame, detector=detect):
    start = perf_counter()
    balls = detector(frame)
    return balls, 1000 * (perf_counter() - start)


def measurement_rows(method, balls, plane, meter=None):
    if not balls:
        yield (method, "no_detection", "", "", "", "", "", "") + (("no_detection", "", "", "", "") if meter else ())
    for ball in balls:
        xyz = plane.measure(ball.center) if plane else None
        status = "in" if xyz is not None else ("out" if plane else "disabled")
        row = (method, status, *[round(v, 3) for v in ball.center], round(ball.score, 4),
               *([round(v, 3) for v in xyz] if xyz is not None else ("", "", "")))
        if meter:
            r = meter.read(ball, method)
            row += (r.status, *["" if v is None else round(v, 3) for v in (r.width, r.focal, r.depth, r.distance)])
        yield row


def save_comparison(directory, frame, view, balls, plane, method, detectors, meter=None, filtered=None):
    # 另一种算法只在保存时对原始帧运行，避免两次采集之间球发生移动。
    other = "Traditional" if method == "YOLO" else "YOLO"
    other_balls, elapsed = timed_detection(frame, detectors[other])
    comparison = draw_detections(frame, other_balls, elapsed, other)
    if meter:
        comparison = draw_diameter(comparison, other_balls, plane, other, meter)
    else:
        comparison = draw_plane(comparison, other_balls, plane)
    columns = MEASURE_COLUMNS + (SIZE_COLUMNS if meter else ()) + FILTER_COLUMNS
    empty = ("",) * len(FILTER_COLUMNS)
    rows = []
    for i, row in enumerate(measurement_rows(method, balls, plane, meter)):
        extra = empty
        if filtered:
            f = filtered[i]
            extra = (f.track_id, round(f.plane_xyz[2], 3) if f.plane_xyz else "",
                     round(f.size_d, 3) if f.size_d is not None else "")
        rows.append(row + extra)
    # 对照算法只有一帧，不能借用当前算法的时间序列。
    rows.extend(row + empty for row in measurement_rows(other, other_balls, plane, meter))
    return save_capture(directory, frame, view, comparison=comparison, rows=rows, columns=columns)


def camera_index(source):
    try:
        return int(source)
    except ValueError:
        pass
    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except ImportError as exc:
        raise ValueError("按名称选择摄像头需要 cv2-enumerate-cameras，也可以传入数字编号") from exc
    devices = list(enumerate_cameras(cv2.CAP_DSHOW))
    matches = [c for c in devices if source and source.casefold() in c.name.casefold()]
    if len(matches) != 1:
        available = "、".join(f"{c.name} ({cv2.CAP_DSHOW + c.index})" for c in devices)
        raise ValueError(f"无法唯一匹配摄像头 {source}，当前设备有 {available or '无'}")
    return cv2.CAP_DSHOW + matches[0].index


def print_readings(balls, plane, method="Traditional", meter=None, filtered=None):
    for i, ball in enumerate(balls):
        line = f"box={ball.box} center={tuple(map(round, ball.center))} score={ball.score:.2f}"
        if plane:
            result = plane.measure(ball.center)
            if result is None:
                line += "  超出标定区"
            else:
                x, y, distance = result
                line += f"  X={x:+.1f} Y={y:.1f} D={distance:.1f} cm"
        if meter:
            r = meter.read(ball, method)
            line += f"  球宽={r.width:.2f} px  直径法={r.status}"
            if r.distance is not None:
                line += f"  Z={r.depth:.1f} cm  水平距离={r.distance:.1f} cm"
        if filtered:
            f = filtered[i]
            if f.plane_xyz:
                line += f"  透视滤波={f.plane_xyz[2]:.2f} cm"
            if f.size_d is not None:
                line += f"  直径滤波={f.size_d:.2f} cm"
        print(line, flush=True)


def load_meter(size, plane, options):
    meter = DiameterMeter(size, options.height_cm, Settings().aspect, options.diameter_file, plane)
    print(f"直径法，镜头高 {meter.height:g} cm，参考点 {options.reference_cm:g} cm，"
          f"独立标定文件 {meter.path}", flush=True)
    for method in ("YOLO", "Traditional"):
        source, fx = meter.source(method)
        print(f"  {method} {source}  fx={fx} px", flush=True)
    return meter


def preview_camera(index, frame_limit, headless, capture_dir=None, *,
                   plane=None, calibrate=None, layout=None, resume=None, yolo_detector=None,
                   diameter_options=None):
    detectors = {"Traditional": detect}
    method = "Traditional"
    title = WINDOW
    if yolo_detector is not None:
        if (plane is None and diameter_options is None) or calibrate:
            raise ValueError("YOLO 测距需要平面标定或启用直径法")
        detectors["YOLO"] = yolo_detector
        method = "YOLO"
        title = "Ping-pong distance | T: YOLO / Traditional"
    if diameter_options:
        title += " | M: Multi | C: Single"
    if plane or calibrate or diameter_options:
        title += " | F: Filter"
    if capture_dir:
        title += " | S: Save comparison" if yolo_detector is not None else " | S: Save image pair"
    title += " | Q: Exit"
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError(f"摄像头 {index} 打开失败，请检查编号和占用情况")
    timings = []
    frame_count = 0
    saved_count = 0
    calibration = None
    meter = sampling = multi = None
    distances = getattr(diameter_options, "multi_cm", None)
    filter_enabled = True
    tracker = DistanceTracker()
    notice = ""
    try:
        while frame_limit is None or frame_count < frame_limit:
            ok, frame = camera.read()
            frame_time = perf_counter()
            if not ok:
                raise RuntimeError(f"摄像头 {index} 取帧失败")
            frame_count += 1
            size = frame.shape[1], frame.shape[0]
            if frame_count == 1 and calibrate:
                calibration = Calibration(size, layout)
                if resume:
                    calibration.restore(resume)
                print(calibration.prompt(), flush=True)
            if plane:
                plane.check_size(size)
            if frame_count == 1 and diameter_options:
                meter = load_meter(size, plane, diameter_options)
                if distances:
                    multi = MultiCalibration(meter, detectors, distances)
            if meter and meter.size != size:
                raise ValueError("直径测距期间分辨率发生变化，请重新标定")
            if calibration and size != calibration.size:
                raise ValueError("标定期间画面分辨率发生变化，请重新标定")
            balls, elapsed = timed_detection(frame, detectors[method])
            measuring = bool(plane or meter) and not (sampling or calibration or multi)
            filtered = (tracker.update(balls, frame_time, plane, meter, method)
                        if measuring and filter_enabled else None)
            if frame_limit is not None:
                timings.append(elapsed)
            if frame_count == 1:
                print(f"摄像头 {index} ({camera.getBackendName()})，{frame.shape[1]}x{frame.shape[0]}，首帧 {len(balls)} 个候选球", flush=True)
            if headless and (plane or meter):
                print_readings(balls, plane, method, meter, filtered)
            if not headless:
                annotated = draw_detections(frame, balls, elapsed, method,
                                            filter_enabled if measuring else None)
                if calibration:
                    calibration.observe(balls)
                if meter:
                    if sampling:
                        both = {name: balls if name == method else detector(frame)
                                for name, detector in detectors.items()}
                        sampling.observe(both)
                        if sampling.count == sampling.frames:
                            if multi:
                                multi.record(sampling)
                                print(f"多点标定 {len(multi.steps)}/4  {multi.message}", flush=True)
                            else:
                                try:
                                    valid = sampling.finish()
                                    notice = "   ".join(f"{name}: {'OK' if name in valid else 'retry'}"
                                                        for name in detectors)
                                    print(f"直径标定 {notice}，本次更新 {valid}", flush=True)
                                except OSError as exc:
                                    notice = "Save failed"
                                    print(f"直径标定保存失败：{exc}", flush=True)
                            sampling = None
                    annotated = draw_diameter(annotated, balls, plane, method, meter,
                                              reference=diameter_options.reference_cm,
                                              sampling=sampling, notice=notice, filtered=filtered, multi=multi)
                elif calibration or plane:
                    annotated = draw_plane(annotated, balls, plane, calibration, filtered=filtered)
                cv2.imshow(title, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if multi:
                    if key in (ord("m"), ord("M")):
                        sampling = multi = None
                        notice = "Cancelled - no changes"
                    elif key in (8, ord("u"), ord("U")):
                        if sampling:
                            sampling = None
                        else:
                            multi.undo()
                    elif key == 32 and not sampling and not multi.complete:
                        sampling = multi.start()
                    elif key in (10, 13) and multi.complete:
                        try:
                            saved = multi.save()
                            notice = "Saved: " + " + ".join(saved)
                            print(f"多点标定已保存至 {meter.path}，{saved}", flush=True)
                            multi = None
                        except ValueError:
                            multi.message = "Failed checks - U to retry"
                        except OSError as exc:
                            multi.message = "Save failed - ENTER to retry"
                            print(f"多点保存失败：{exc}", flush=True)
                    continue
                if meter and not sampling and key in (ord("m"), ord("M")):
                    multi = MultiCalibration(meter, detectors, distances or MultiCalibration.defaults)
                    tracker = DistanceTracker()
                    continue
                if yolo_detector is not None and key in (ord("t"), ord("T")):
                    method = "Traditional" if method == "YOLO" else "YOLO"
                    tracker = DistanceTracker()
                    print(f"已切换至 {method}", flush=True)
                if measuring and key in (ord("f"), ord("F")):
                    filter_enabled = not filter_enabled
                    tracker = DistanceTracker()
                    print("测距滤波已" + ("开启" if filter_enabled else "关闭"), flush=True)
                if meter and sampling is None and key in (ord("c"), ord("C")):
                    tracker = DistanceTracker()
                    sampling = DiameterCalibration(meter, diameter_options.reference_cm, detectors)
                    print(f"正在采集 {sampling.reference:g} cm 参考球，请保持球静止", flush=True)
                if calibration and key != 255:
                    try:
                        if key == 32:
                            calibration.record()
                        elif key in (8, ord("u"), ord("U")):
                            calibration.undo()
                        elif key in (ord("r"), ord("R")):
                            calibration = Calibration(size, layout)
                        elif key in (10, 13) and calibration.check is not None:
                            calibration.plane.save(calibrate, calibration.points[4])
                            plane = calibration.plane
                            calibration = None
                            print(f"已保存标定 {calibrate.resolve()}，开始测距", flush=True)
                        if calibration:
                            print(calibration.prompt(), flush=True)
                    except (ValueError, OSError) as exc:
                        print(f"标定提示：{exc}", flush=True)
                if capture_dir and key in (ord("s"), ord("S")):
                    try:
                        if yolo_detector is not None:
                            saved = save_comparison(capture_dir, frame, annotated, balls, plane, method,
                                                    detectors, meter, filtered)
                        else:
                            saved = save_capture(capture_dir, frame, annotated, calibration)
                    except OSError as exc:
                        print(f"保存失败：{exc}", flush=True)
                    else:
                        saved_count += 1
                        cv2.setWindowTitle(title, f"{title} | Saved: {saved_count}")
                        print(f"已保存：{saved.resolve()}", flush=True)
    finally:
        camera.release()
        if not headless:
            cv2.destroyAllWindows()
    if timings:
        print(f"检测了 {frame_count} 帧，检测中位耗时 {median(timings):.1f} ms")


def preview_image(path, plane, output, show, *, detector=detect, method="Traditional", diameter_options=None):
    frame = read_image(path)
    if plane:
        plane.check_size(frame.shape[1::-1])
    meter = load_meter(frame.shape[1::-1], plane, diameter_options) if diameter_options else None
    balls, elapsed = timed_detection(frame, detector)
    print(f"{method} 检测到 {len(balls)} 个候选球，耗时 {elapsed:.1f} ms")
    print_readings(balls, plane, method, meter)
    if output or show:
        annotated = draw_detections(frame, balls, elapsed, method)
        if meter:
            annotated = draw_diameter(annotated, balls, plane, method, meter)
        elif plane:
            annotated = draw_plane(annotated, balls, plane)
        if output:
            write_image(output, annotated)
        if show:
            cv2.imshow(f"{method} ping-pong detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", help="OpenCV 摄像头编号或 Windows DirectShow 设备名，例如 DECXIN")
    source.add_argument("--image", type=Path, help="单张原图")
    parser.add_argument("--output", type=Path, help="保存图片模式的检测结果")
    parser.add_argument("--show", action="store_true", help="查看单张图片的检测结果")
    parser.add_argument("--frames", type=int, help="摄像头测试的帧数")
    parser.add_argument("--headless", action="store_true", help="摄像头只取帧和计时")
    parser.add_argument("--capture-dir", type=Path, help="预览中按 S 保存同一帧的原图和检测图")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", nargs="?", type=Path, const=DEFAULT_PATH, metavar="JSON",
                      help="用一颗球标定四角并检查中心，确认后保存并开始测距")
    mode.add_argument("--plane", nargs="?", type=Path, const=DEFAULT_PATH, metavar="JSON",
                      help="加载标定文件进行透视测距，默认读取脚本旁的 ball_plane.json")
    parser.add_argument("--layout-cm", type=float, nargs=3, metavar=("WIDTH", "NEAR", "FAR"),
                        help="标定区宽度、近边和远边到原点的前向距离，单位 cm，默认 40 40 80")
    parser.add_argument("--near-width-cm", type=float, metavar="WIDTH",
                        help="单独设置近边总宽度，例如 20 表示近处左右各 10 cm，默认同远边")
    parser.add_argument("--resume", type=Path, help="机位不变时，使用按 S 保存的 progress.json 继续标定")
    args = parser.parse_args()
    if args.camera is not None:
        args.camera = camera_index(args.camera)
    if args.image is not None and (args.frames is not None or args.headless or args.capture_dir):
        parser.error("--frames、--headless 和 --capture-dir 用于摄像头模式")
    if args.camera is not None and (args.camera < 0 or args.output is not None or args.show):
        parser.error("摄像头编号须为非负整数，--output 和 --show 用于图片模式")
    if (args.frames is not None and args.frames < 1) or (args.headless and args.frames is None):
        parser.error("无窗口测试需要指定正数 --frames")
    if args.headless and args.capture_dir:
        parser.error("按键保存需要运行摄像头预览窗口")
    if args.calibrate and (args.camera is None or args.headless):
        parser.error("--calibrate 需要摄像头预览窗口")
    if args.resume and not args.calibrate:
        parser.error("--resume 需要同时指定 --calibrate")
    if (args.layout_cm or args.near_width_cm is not None) and not args.calibrate:
        parser.error("--layout-cm 和 --near-width-cm 仅在 --calibrate 时使用")
    if args.plane and not args.plane.is_file():
        parser.error(f"未找到 {args.plane}，请先运行 --camera DECXIN --calibrate")

    cv2.setNumThreads(2)
    plane = BallPlane.load(args.plane) if args.plane else None
    if args.camera is not None:
        layout = Layout(*(args.layout_cm or ()), near_width_cm=args.near_width_cm)
        preview_camera(args.camera, args.frames, args.headless, args.capture_dir,
                       plane=plane, calibrate=args.calibrate, layout=layout, resume=args.resume)
        return
    preview_image(args.image, plane, args.output, args.show)


def main():
    try:
        run()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"无法运行预览：{exc}") from exc


if __name__ == "__main__":
    main()
