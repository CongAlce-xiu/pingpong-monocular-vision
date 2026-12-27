"""将公开白球照片与公开无球背景组合，补充不同尺度的训练样本。"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


SIZE = (640, 480)
FULL_BALLS = {4, 5, 7, 8, 9, 13, 14, 30, 33, 34, 38, 41}


def manifest(root, split):
    for line in (root / f"{split}.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            image = root / line
            label = root / "labels" / split / image.with_suffix(".txt").name
            yield image, label


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def background_canvas(image):
    width, height = SIZE
    scale = max(width / image.shape[1], height / image.shape[0])
    image = cv2.resize(image, None, fx=scale, fy=scale)
    left = (image.shape[1] - width) // 2
    top = (image.shape[0] - height) // 2
    return image[top : top + height, left : left + width].copy()


def crop_ball(image, label):
    height, width = image.shape[:2]
    _, cx, cy, box_w, box_h = map(float, label.read_text().split())
    x1, x2 = round((cx - box_w / 2) * width), round((cx + box_w / 2) * width)
    y1, y2 = round((cy - box_h / 2) * height), round((cy + box_h / 2) * height)
    return image[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)]


def composite(background, source, rng):
    width, height = SIZE
    image = background.copy()
    ball_h = round(float(np.exp(rng.uniform(np.log(17), np.log(245)))))
    ball_w = round(ball_h * rng.uniform(.85, 1.4))
    center_x = int(rng.integers(ball_w // 2 + 5, width - ball_w // 2 - 5))
    center_y = int(rng.integers(ball_h // 2 + 5, height - ball_h // 2 - 5))
    x1, y1 = center_x - ball_w // 2, center_y - ball_h // 2

    shadow = image.copy()
    shadow_center = (center_x + ball_w // 9, center_y + ball_h * 4 // 10)
    cv2.ellipse(shadow, shadow_center, (ball_w // 2, max(2, ball_h // 7)),
                0, 0, 360, (18, 18, 18), -1, cv2.LINE_AA)
    radius = max(1, ball_h // 24)
    shadow = cv2.GaussianBlur(shadow, (radius * 2 + 1, radius * 2 + 1), 0)
    image = cv2.addWeighted(image, .84, shadow, .16, 0)

    ball = cv2.resize(source, (ball_w, ball_h), interpolation=cv2.INTER_AREA)
    ball = np.clip(ball.astype(np.float32) * rng.uniform(.72, 1.19), 0, 255)
    mask = np.zeros((ball_h, ball_w), dtype=np.uint8)
    cv2.ellipse(mask, (ball_w // 2, ball_h // 2), (ball_w // 2 - 1, ball_h // 2 - 1),
                0, 0, 360, 255, -1, cv2.LINE_AA)
    alpha = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
    region = image[y1 : y1 + ball_h, x1 : x1 + ball_w]
    region[:] = (region * (1 - alpha) + ball * alpha).astype(np.uint8)
    coords = ((x1 + ball_w / 2) / width, (y1 + ball_h / 2) / height,
              ball_w / width, ball_h / height)
    return image, "0 " + " ".join(f"{value:.8f}" for value in coords) + "\n"


def stage_split(root, split, records):
    images, labels = root / "images" / split, root / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    entries = []
    for image, label in records:
        name = f"{image.parent.parent.parent.name}_{image.name}"
        shutil.copyfile(image, images / name)
        shutil.copyfile(label, labels / Path(name).with_suffix(".txt").name)
        entries.append(f"./images/{split}/{name}")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--white", type=Path, default=Path("datasets/public_white"))
    parser.add_argument("--backgrounds", type=Path, default=Path("datasets/public_pingpong"))
    parser.add_argument("--out", type=Path, default=Path("datasets/public_white_augmented"))
    parser.add_argument("--count", type=int, default=320)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count 至少为 1。")

    white_train = list(manifest(args.white, "train"))
    robot_negatives = [
        pair for pair in manifest(args.backgrounds, "train") if pair[1].stat().st_size == 0
    ]
    all_train = white_train + robot_negatives
    background_images = [
        background_canvas(read_image(image)) for image, label in all_train if label.stat().st_size == 0
    ]
    cutouts = [
        crop_ball(read_image(image), label) for image, label in white_train
        if image.name.startswith("ping_pong_ball_") and int(image.stem.rsplit("_", 1)[-1]) in FULL_BALLS
    ]
    if not background_images or not cutouts:
        raise ValueError("公开白球前景或无球背景缺失。")

    root = args.out
    train_entries = stage_split(root, "train", all_train)
    valid_entries = stage_split(root, "val", manifest(args.white, "val"))
    rng = np.random.default_rng(42)
    for index in range(args.count):
        img, label = composite(
            background_images[rng.integers(len(background_images))],
            cutouts[rng.integers(len(cutouts))], rng,
        )
        stem = f"composite_{index:04d}"
        ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 91])
        if not ok:
            raise OSError(f"图片编码失败：{stem}")
        encoded.tofile(root / "images" / "train" / f"{stem}.jpg")
        (root / "labels" / "train" / f"{stem}.txt").write_text(label, encoding="utf-8")
        train_entries.append(f"./images/train/{stem}.jpg")

    for split, entries in (("train", train_entries), ("val", valid_entries)):
        (root / f"{split}.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "train: train.txt\nval: val.txt\nnames:\n  0: ping_pong_ball\n", encoding="utf-8"
    )
    (root / "SOURCE.txt").write_text(
        (args.white / "SOURCE.txt").read_text(encoding="utf-8") + "\n"
        + (args.backgrounds / "SOURCE.txt").read_text(encoding="utf-8") + "\n"
        + f"Changes: {args.count} composites with public white-ball cutouts and public backgrounds.\n",
        encoding="utf-8",
    )
    print(f"训练 {len(train_entries)} 张（合成 {args.count} 张），验证 {len(valid_entries)} 张")


if __name__ == "__main__":
    main()
