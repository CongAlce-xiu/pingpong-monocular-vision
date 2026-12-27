"""用相同阈值在本机对比微调前后的白球检测。"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou


# 最早一批实拍的人工标注，使用原始 640×480 像素坐标。
EARLY_CAPTURES = {
    "20261206_193405_367079": (162, 66, 420, 260),
    "20261206_193422_153429": (226, 66, 404, 204),
    "20261206_193435_238397": (204, 110, 382, 242),
    "20261206_193458_659428": (264, 132, 310, 174),
    "20261206_193515_963700": (108, 188, 264, 304),
    "20261206_193530_817133": (82, 76, 210, 174),
    "20261206_193541_128003": (225, 91, 300, 180),
    "20261206_193600_864995": (246, 152, 376, 250),
    "20261206_193611_215682": (122, 70, 272, 191),
    "20261206_193617_185751": (226, 220, 376, 329),
}


def annotation_pixels(path, width, height):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            _, x, y, w, h = map(float, line.split())
            boxes.append(((x - w / 2) * width, (y - h / 2) * height,
                          (x + w / 2) * width, (y + h / 2) * height))
    return boxes


def match_predictions(predictions, targets):
    overlaps = box_iou(predictions.xyxy.cpu(), torch.tensor(targets, dtype=torch.float32).reshape(-1, 4))
    remaining = set(range(len(targets)))
    matched = set()
    for index in predictions.conf.argsort(descending=True).tolist():
        if not remaining:
            break
        closest = max(remaining, key=lambda target: overlaps[index, target].item())
        if overlaps[index, closest].item() >= 0.5:
            remaining.remove(closest)
            matched.add(index)
    return matched, remaining


def tile(result, targets, matched, missed, title):
    image = result.orig_img.copy()
    for i in missed:
        x1, y1, x2, y2 = map(round, targets[i])
        cv2.rectangle(image, (x1, y1), (x2, y2), (20, 215, 250), 3)
    for i, (coords, score) in enumerate(zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())):
        x1, y1, x2, y2 = map(round, coords)
        color = (45, 215, 45) if i in matched else (40, 45, 245)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        cv2.putText(image, f"{score:.2f}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    image = cv2.resize(image, (360, 270), interpolation=cv2.INTER_AREA)
    padded = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(35, 35, 35))
    cv2.putText(padded, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return padded


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/white_ball_finetune"))
    parser.add_argument("--captures", type=Path, default=Path("captures"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    samples = {}
    with (args.dataset / "split.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "val":
                image = (args.dataset / "images" / "val" / row["image"]).resolve()
                label = args.dataset / "labels" / "val" / image.with_suffix(".txt").name
                samples[image] = ("validation", row["scene"], row["image"], label)
    for capture, coords in EARLY_CAPTURES.items():
        image = (args.captures / capture / "original.png").resolve()
        samples[image] = ("early_captures", "", capture, [coords])

    rows = []
    errors = []
    thumbnails = {}
    per_image = {}
    for version, weights in (("old", args.old), ("new", args.new)):
        stats = Counter()
        seen = set()
        predictions = YOLO(str(weights)).predict(
            source=[str(path) for path in samples], imgsz=640, conf=args.conf, iou=0.7,
            device="cpu", batch=4, stream=True, verbose=False,
        )
        for result in predictions:
            image = Path(result.path).resolve()
            split, scene, name, labels = samples[image]
            seen.add(image)
            height, width = result.orig_shape
            if isinstance(labels, Path):
                targets = annotation_pixels(labels, width, height)
            else:
                if (width, height) != (640, 480):
                    raise ValueError(f"Unexpected resolution for {image}")
                targets = labels
            matched, missed = match_predictions(result.boxes, targets)
            tp, fp, fn = len(matched), len(result.boxes) - len(matched), len(missed)
            rows.append(dict(model=version, split=split, scene=scene, image=name,
                             balls=len(targets), tp=tp, fp=fp, fn=fn))
            stats.update({(split, "tp"): tp, (split, "fp"): fp, (split, "fn"): fn,
                          (split, "negative_fp"): int(not targets and fp > 0)})
            per_image.setdefault(image, {})[version] = (fp, fn)
            thumbnails[image, version] = tile(result, targets, matched, missed, f"{version.upper()}  {Path(name).stem[-15:]}")
            for index, (box, conf) in enumerate(zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())):
                if index not in matched:
                    x1, y1, x2, y2 = map(round, box)
                    errors.append(dict(model=version, split=split, scene=scene, image=name,
                                       conf=round(conf, 4), x1=x1, y1=y1, x2=x2, y2=y2))
        if seen != samples.keys():
            raise RuntimeError("Some images did not return inference results")
        for split in ("validation", "early_captures"):
            print(version, split, {key: stats[split, key] for key in ("tp", "fp", "fn", "negative_fp")}, flush=True)

    write_csv(args.out / "webcam_comparison.csv", rows, ("model", "split", "scene", "image", "balls", "tp", "fp", "fn"))
    write_csv(args.out / "webcam_false_positives.csv", errors,
              ("model", "split", "scene", "image", "conf", "x1", "y1", "x2", "y2"))
    selected = []
    for scene in ("mouse_only", "earbud_case_closeups", "two_balls_and_mouse", "ball_and_earbud_case", ""):
        eligible = [image for image, sample in samples.items() if sample[1] == scene]
        if eligible:
            selected.append(max(eligible, key=lambda image: sum(per_image[image]["old"]) - sum(per_image[image]["new"])))
    gallery = np.vstack([np.hstack((thumbnails[image, "old"], thumbnails[image, "new"])) for image in selected])
    ok, encoded = cv2.imencode(".jpg", gallery, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise RuntimeError("Could not encode the comparison image")
    encoded.tofile(args.out / "webcam_comparison.jpg")


if __name__ == "__main__":
    main()
