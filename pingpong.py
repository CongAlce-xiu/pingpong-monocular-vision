"""训练、评估和运行乒乓球 YOLO 检测。"""

import argparse
from datetime import datetime
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory


CODE = Path(__file__).resolve().parent
WHITE_WEIGHTS = CODE / "runs" / "pingpong_white_webcam_autodl" / "best.pt"


def existing_file(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"文件不存在：{path}")
    return str(path)


def image_source(value):
    if value.isdecimal():
        return int(value)
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise argparse.ArgumentTypeError(f"找不到图像或视频来源：{path}")
    return str(path)


def add_runtime_options(parser):
    parser.add_argument("--device", default="cpu", help="cpu 或 CUDA 卡号，例如 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", type=Path, default=Path("runs"), help="输出目录")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="从预训练权重微调")
    add_runtime_options(train)
    train.add_argument("--data", required=True, type=existing_file, help="数据集 YAML")
    train.add_argument("--weights", default="yolov8n.pt", help="预训练权重名称或本地路径")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--name", default="pingpong_train")

    evaluate = commands.add_parser("evaluate", help="评估指定数据集划分")
    add_runtime_options(evaluate)
    evaluate.add_argument("--weights", required=True, type=existing_file)
    evaluate.add_argument("--data", required=True, type=existing_file)
    evaluate.add_argument("--split", choices=("val", "test"), default="val")
    evaluate.add_argument("--batch", type=int, default=8)
    evaluate.add_argument("--workers", type=int, default=0)

    predict = commands.add_parser("predict", help="检测摄像头、图像或视频中的球")
    add_runtime_options(predict)
    predict.add_argument("--weights", required=True, type=existing_file)
    predict.add_argument("--source", required=True, type=image_source, help="摄像头编号、图像或视频路径")
    predict.add_argument("--conf", type=float, default=0.25)
    predict.add_argument("--class-id", type=int, help="仅检测指定类别，例如 COCO sports ball 的 32")
    predict.add_argument("--show", action="store_true", help="显示检测框和数量，按 Q 或 Esc 退出")
    predict.add_argument("--save", action="store_true", help="保存带检测框的图像或视频")
    predict.add_argument("--capture-dir", type=Path, help="预览时按 S 保存同一帧的原图和检测图")

    measure = commands.add_parser("measure", help="单目测距，按 T 切换 YOLO 和传统算法")
    source = measure.add_mutually_exclusive_group()
    source.add_argument("--camera", help="摄像头编号或 Windows 设备名，默认 DECXIN")
    source.add_argument("--image", type=Path, help="回放同一机位拍摄的原图")
    measure.add_argument("--weights", type=existing_file, default=str(WHITE_WEIGHTS))
    measure.add_argument("--plane", type=Path, help="默认读取 traditional_vision/ball_plane.json")
    measure.add_argument("--diameter", action="store_true", help="增加 40 mm 球直径测距，按 C 用尺量位置标定")
    measure.add_argument("--no-plane", action="store_true", help="在 --diameter 模式下完全不读取透视标定")
    measure.add_argument("--diameter-file", type=Path, help="直径法标定文件，默认 traditional_vision/ball_diameter.json")
    measure.add_argument("--height-cm", type=float, help="镜头高度，默认读取透视标定记录，旧版记录使用 21 cm")
    measure.add_argument("--reference-cm", type=float, default=50.0, help="按 C 时球与镜头正下方的桌面距离，默认 50 cm")
    measure.add_argument("--multi-cm", type=float, nargs=4, metavar=("NEAR", "MID", "FAR", "CHECK"),
                         help="启动多点标定，前三个位置拟合，末位检查，例如 40 50 60 55")
    measure.add_argument("--device", default="cpu", help="cpu 或 CUDA 卡号")
    measure.add_argument("--imgsz", type=int, default=640)
    measure.add_argument("--conf", type=float, default=0.30, help="YOLO 置信度阈值，默认 0.30")
    measure.add_argument("--class-id", type=int, default=0, help="乒乓球类别编号，默认 0")
    measure.add_argument("--capture-dir", type=Path, help="按 S 保存同帧对比，默认 captures_distance")
    measure.add_argument("--frames", type=int, help="摄像头运行指定帧数后退出")
    measure.add_argument("--headless", action="store_true", help="摄像头测试时只打印读数，配合 --frames")
    measure.add_argument("--output", type=Path, help="图片模式保存带读数的结果图")
    measure.add_argument("--show", action="store_true", help="图片模式显示结果，摄像头默认显示")
    return parser


def yolo_balls(result):
    """Ultralytics 的 xyxy 位于原图坐标系。保留浮点框中心，画框时才取整。"""
    from traditional_vision.detector import Ball

    boxes = result.boxes
    balls = []
    for box, score in zip(boxes.xyxy.tolist(), boxes.conf.tolist()):
        x1, y1, x2, y2 = box
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        balls.append(Ball(tuple(map(round, box)), center, score, x2 - x1))
    return balls


def load_yolo_detector(weights, class_id=0, conf=0.30, device="cpu", imgsz=640):
    """测距和同帧演示使用相同的模型调用和原图坐标转换。"""
    from ultralytics import YOLO
    model = YOLO(weights, task="detect")
    if class_id not in model.names:
        raise ValueError(f"权重中没有类别 {class_id}，可用类别为 {model.names}")

    def detect_yolo(frame):
        result = model.predict(source=frame, conf=conf, classes=[class_id],
                               device=device, imgsz=imgsz, verbose=False, save=False)[0]
        return yolo_balls(result)

    return detect_yolo, model.names[class_id]


def measure_distance(args):
    import cv2
    from traditional_vision.diameter import DIAMETER_FILE, MultiCalibration
    from traditional_vision.perspective import BallPlane, DEFAULT_PATH
    from traditional_vision.preview import camera_index, preview_camera, preview_image

    if not 0 <= args.conf <= 1 or args.imgsz <= 0:
        raise ValueError("置信度须在 0 到 1 之间，推理尺寸须大于 0")
    if args.image and (args.frames is not None or args.headless or args.capture_dir):
        raise ValueError("--frames、--headless 和 --capture-dir 只用于摄像头模式")
    if not args.image and args.output:
        raise ValueError("--output 只用于图片模式，摄像头模式下按 S 保存")
    if (args.frames is not None and args.frames < 1) or (args.headless and not args.frames):
        raise ValueError("无窗口测试需要指定正数 --frames")
    if args.headless and args.capture_dir:
        raise ValueError("保存实拍对照需要预览窗口")
    if args.no_plane and (args.plane or not args.diameter):
        raise ValueError("--no-plane 需要 --diameter，与 --plane 互斥")
    if args.multi_cm:
        if not args.diameter or args.headless or args.image:
            raise ValueError("--multi-cm 需要 --diameter 和实时摄像头预览")
        MultiCalibration.check_layout(args.multi_cm)
    if args.diameter_file and not args.diameter:
        raise ValueError("--diameter-file 需要 --diameter")
    if args.diameter and not (isfinite(args.reference_cm) and args.reference_cm > 0):
        raise ValueError("标定的水平距离须为正数")
    args.diameter_file = args.diameter_file or DIAMETER_FILE
    options = args if args.diameter else None
    plane_path = args.plane or DEFAULT_PATH
    plane = None
    if not args.no_plane:
        if plane_path.is_file():
            plane = BallPlane.load(plane_path)
        elif args.plane or not args.diameter:
            raise ValueError(f"找不到 {plane_path}，请先标定或使用 --diameter --no-plane")
    if not args.image:
        index = camera_index(args.camera or "DECXIN")
        if index < 0:
            raise ValueError("摄像头编号须为非负整数")

    if args.height_cm is None:
        args.height_cm = (plane.height_cm if plane else None) or 21.0
    detect_yolo, class_name = load_yolo_detector(args.weights, args.class_id, args.conf, args.device, args.imgsz)
    cv2.setNumThreads(2)
    print(f"YOLO 测距，类别 {class_name}，阈值 {args.conf:g}，"
          f"透视标定 {plane_path if plane else '未启用'}", flush=True)
    if args.image:
        preview_image(args.image, plane, args.output, args.show, detector=detect_yolo, method="YOLO",
                      diameter_options=options)
        return
    captures = None if args.headless else args.capture_dir or CODE / "captures_distance"
    preview_camera(index, args.frames, args.headless, captures, plane=plane, yolo_detector=detect_yolo,
                   diameter_options=options)


def save_capture(directory, original, annotated):
    import cv2

    directory.mkdir(parents=True, exist_ok=True)
    captured = directory / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with TemporaryDirectory(prefix=".capture_", dir=directory) as staging:
        pair = Path(staging) / captured.name
        pair.mkdir()
        for filename, picture in (("original.png", original), ("detected.png", annotated)):
            encoded, buffer = cv2.imencode(".png", picture)
            if not encoded:
                raise OSError(f"图片编码失败：{filename}")
            (pair / filename).write_bytes(buffer.tobytes())
        pair.rename(captured)
    return captured


def show_predictions(model, args, runtime):
    import cv2
    from ultralytics.data.utils import IMG_FORMATS

    classes = [args.class_id] if args.class_id is not None else None
    predictions = model.predict(
        source=args.source, conf=args.conf, classes=classes, stream=True, save=args.save,
        name="pingpong_predict", verbose=False, **runtime,
    )
    window = "Ping-pong detection"
    if args.capture_dir:
        window += " | S: Save image pair | Q: Exit"
        print(f"实拍保存目录：{args.capture_dir.resolve()}", flush=True)
    captured_count = 0
    try:
        for result in predictions:
            count = len(result.boxes)
            if args.show:
                frame = result.plot()
                cv2.putText(
                    frame, f"Balls: {count}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2, cv2.LINE_AA,
                )
                cv2.imshow(window, frame)
                is_image = Path(result.path).suffix.lower().lstrip(".") in IMG_FORMATS
                key = cv2.waitKey(0 if is_image else 1) & 0xFF
                if args.capture_dir and key in (ord("s"), ord("S")):
                    try:
                        saved = save_capture(args.capture_dir, result.orig_img, frame)
                    except OSError as exc:
                        print(f"实拍保存失败：{exc}", flush=True)
                    else:
                        captured_count += 1
                        cv2.setWindowTitle(window, f"{window} | Saved: {captured_count}")
                        print(f"已保存原图和检测图：{saved}", flush=True)
                if key in (ord("q"), ord("Q"), 27):
                    break
            else:
                print(f"{result.path}: {count} ball(s)", flush=True)
    finally:
        predictions.close()
        if args.show:
            cv2.destroyAllWindows()


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "measure":
        try:
            measure_distance(args)
        except (ValueError, OSError, RuntimeError) as exc:
            raise SystemExit(f"无法运行测距：{exc}") from exc
        return
    if args.command == "predict":
        if args.capture_dir and not args.show:
            parser.error("使用 --capture-dir 时请同时指定 --show。")
        if isinstance(args.source, int) and not (args.show or args.save):
            parser.error("摄像头推理请指定 --show 或 --save。")

    from ultralytics import YOLO

    model = YOLO(args.weights, task="detect")
    runtime = dict(device=args.device, imgsz=args.imgsz, project=str(args.project.resolve()))

    if args.command == "train":
        model.train(
            data=args.data, epochs=args.epochs, batch=args.batch, workers=args.workers,
            name=args.name, **runtime,
        )
        print(f"最佳权重：{model.trainer.best}")
    elif args.command == "evaluate":
        metrics = model.val(
            data=args.data, split=args.split, batch=args.batch, workers=args.workers,
            name=f"pingpong_{args.split}", **runtime,
        )
        print(f"Precision={metrics.box.mp:.4f} Recall={metrics.box.mr:.4f}")
        print(f"mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}")
        print(f"评估输出：{metrics.save_dir}")
    else:
        show_predictions(model, args, runtime)


if __name__ == "__main__":
    main()
