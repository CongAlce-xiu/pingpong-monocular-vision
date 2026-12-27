"""用相同实拍照片和 IoU 阈值，对比传统检测与现有 YOLO 结果。"""

import argparse
import csv
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from detector import box_iou
from preview import read_image, timed_detection, write_image


HERE = Path(__file__).resolve().parent
CODE = HERE.parent


def yolo_boxes(path, width, height):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            _, x, y, w, h = map(float, line.split())
            boxes.append(((x - w / 2) * width, (y - h / 2) * height,
                          (x + w / 2) * width, (y + h / 2) * height))
    return boxes


def match(balls, targets):
    unmatched = set(range(len(targets)))
    correct = set()
    for i, ball in enumerate(balls):
        closest = max(unmatched, key=lambda k: box_iou(ball.box, targets[k]), default=None)
        if closest is not None and box_iou(ball.box, targets[closest]) >= 0.5:
            unmatched.remove(closest)
            correct.add(i)
    return correct, unmatched


def make_tile(frame, balls, correct, targets, missed, name):
    result = frame.copy()
    for i in missed:
        x1, y1, x2, y2 = map(round, targets[i])
        cv2.rectangle(result, (x1, y1), (x2, y2), (10, 220, 255), 3)
    for i, ball in enumerate(balls):
        x1, y1, x2, y2 = ball.box
        color = (45, 215, 45) if i in correct else (40, 45, 245)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 3)
        cv2.putText(result, f"{ball.score:.2f}", (x1, max(17, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 2)
    tile = cv2.copyMakeBorder(cv2.resize(result, (320, 240)), 27, 0, 0, 0, cv2.BORDER_CONSTANT)
    caption = f"{Path(name).stem[-13:]}   TP {len(correct)}  FP {len(balls)-len(correct)}  FN {len(missed)}"
    cv2.putText(tile, caption, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    dataset = CODE / "datasets" / "white_ball_finetune"
    baseline = CODE / "runs" / "pingpong_white_webcam_autodl" / "webcam_comparison.csv"
    with baseline.open(encoding="utf-8-sig", newline="") as stream:
        yolo = {(row["split"], row["image"]): row for row in csv.DictReader(stream) if row["model"] == "new"}

    samples = []
    with (dataset / "split.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "val":
                image = dataset / "images" / "val" / row["image"]
                label = dataset / "labels" / "val" / image.with_suffix(".txt").name
                samples.append(("validation", row["scene"], row["image"], image, label))
    with (HERE / "early_capture_boxes.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["capture"]
            image = CODE / "captures" / name / "original.png"
            box = tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
            samples.append(("early_captures", "", name, image, [box]))
    if yolo.keys() != {(split, name) for split, _, name, _, _ in samples}:
        raise ValueError("YOLO 对比记录与本次实拍列表不一致")

    cv2.setNumThreads(2)
    timed_detection(read_image(samples[0][3]))
    results = []
    tiles = []
    for split, scene, name, path, label in samples:
        frame = read_image(path)
        height, width = frame.shape[:2]
        if isinstance(label, Path):
            targets = yolo_boxes(label, width, height)
        else:
            if (width, height) != (640, 480):
                raise ValueError(f"原始测试图的像素标注需要 640×480：{name}")
            targets = label
        balls, elapsed = timed_detection(frame)
        correct, missed = match(balls, targets)
        reference = yolo[split, name]
        if len(targets) != int(reference["balls"]):
            raise ValueError(f"标注数量不同：{name}")
        values = {"split": split, "scene": scene, "image": name, "balls": len(targets),
                  "traditional_tp": len(correct), "traditional_fp": len(balls) - len(correct),
                  "traditional_fn": len(missed), "traditional_ms": round(elapsed, 2),
                  "yolo_tp": int(reference["tp"]), "yolo_fp": int(reference["fp"]), "yolo_fn": int(reference["fn"])}
        results.append(values)
        tiles.append(make_tile(frame, balls, correct, targets, missed, name))

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    selected = []
    for group in ("reflective_floor", "ball_and_earbud_case", "mouse_only", "earbud_case_closeups", "two_balls_and_mouse", ""):
        ids = [i for i, row in enumerate(results) if row["scene"] == group]
        selected.append(max(ids, key=lambda i: results[i]["traditional_fp"] + results[i]["traditional_fn"]))
    image = np.vstack([np.hstack([tiles[i] for i in selected[offset:offset + 3]]) for offset in (0, 3)])
    write_image(args.out / "examples.jpg", image)

    for split in ("validation", "early_captures"):
        rows = [row for row in results if row["split"] == split]
        print(f"{split}  {len(rows)} 张  {sum(row['balls'] for row in rows)} 个球")
        for method in ("traditional", "yolo"):
            metrics = {key: sum(row[f"{method}_{key}"] for row in rows) for key in ("tp", "fp", "fn")}
            print(f"  {method}  {metrics}")
    print(f"CPU 中位耗时 {median(row['traditional_ms'] for row in results):.1f} ms/帧")


if __name__ == "__main__":
    main()
