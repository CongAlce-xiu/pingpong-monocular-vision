"""将公开 Spheres 2027 白球照片及相似负样本整理成 YOLO 数据集。"""

import argparse
import csv
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image, ImageOps


DATASET = "dimaby/spheres-2027"
VERSION = 2
SOURCE_DIR = "spheres2027_v1.1_dataset"
DOWNLOAD_ROOT = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"


def download(filename):
    url = f"{DOWNLOAD_ROOT}/{quote(f'{SOURCE_DIR}/{filename}', safe='')}?datasetVersionNumber={VERSION}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def ball_label(row, width, height):
    # 数据卡将裁剪框边长定义为球半径的 2.5 倍。
    crop_size = float(row["crop_side"]) * min(width, height)
    center_x = float(row["crop_x0"]) * width + crop_size / 2
    center_y = float(row["crop_y0"]) * height + crop_size / 2
    radius = crop_size / 2.5
    left, right = max(0, center_x - radius), min(width, center_x + radius)
    top, bottom = max(0, center_y - radius), min(height, center_y + radius)
    bbox = (
        (left + right) / (2 * width), (top + bottom) / (2 * height),
        (right - left) / width, (bottom - top) / height,
    )
    return "0 " + " ".join(f"{coord:.8f}" for coord in bbox) + "\n"


def select_samples(records):
    splits = {"train": [], "val": []}
    rng = random.Random(42)
    for row in records:
        if (
            row["class"] == "ping_pong_ball"
            and row["crop_status"] in {"ok", "override"}
            and not row["crop_flags"]
        ):
            # 将同一布面和布景系列完整留到验证集。
            split = "val" if 15 <= int(row["k"]) <= 28 else "train"
            splits[split].append(row)

    for category, limit in (("egg", 20), ("frosted_glass", 12), ("styrofoam_ball", 14)):
        candidates = [
            row for row in records
            if row["class"] == category and row["second_class"] != "ping_pong_ball"
        ]
        if category == "egg":
            for row in candidates:
                if row["object_id"] == "o0086":
                    splits["val"].append(row)
            candidates = [row for row in candidates if row["object_id"] != "o0086"]
        splits["train"].extend(rng.sample(candidates, min(limit, len(candidates))))
    return splits


def write_split(root, split, records):
    images = root / "images" / split
    labels = root / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)

    def save_record(row):
        image_path = images / Path(row["file"]).name
        if not image_path.exists():
            with Image.open(io.BytesIO(download(row["file"]))) as original:
                upright = ImageOps.exif_transpose(original).convert("RGB")
                upright.thumbnail((960, 960), Image.Resampling.LANCZOS)
                temporary = image_path.with_suffix(".part")
                upright.save(temporary, format="JPEG", quality=94)
                temporary.replace(image_path)
        label = ""
        if row["class"] == "ping_pong_ball":
            with Image.open(image_path) as image:
                label = ball_label(row, *image.size)
        (labels / image_path.with_suffix(".txt").name).write_text(label, encoding="utf-8")
        return f"./images/{split}/{image_path.name}"

    with ThreadPoolExecutor(max_workers=6) as executor:
        entries = list(executor.map(save_record, records))
    (root / f"{split}.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")
    positives = sum(row["class"] == "ping_pong_ball" for row in records)
    print(f"{split}：{positives} 张白球，{len(entries) - positives} 张相似负样本", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("datasets/public_white"))
    args = parser.parse_args()
    root = args.out.resolve()
    metadata = download("metadata.csv").decode("utf-8-sig")
    samples = select_samples(list(csv.DictReader(io.StringIO(metadata))))
    for split, rows in samples.items():
        write_split(root, split, rows)

    (root / "data.yaml").write_text(
        "train: train.txt\nval: val.txt\nnames:\n  0: ping_pong_ball\n", encoding="utf-8"
    )
    (root / "SOURCE.txt").write_text(
        f"Spheres 2027 v1.1 by dimaby\nhttps://www.kaggle.com/datasets/{DATASET}\n"
        f"Kaggle version: {VERSION}\nLicense: CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/\n"
        "Changes: selected white ping-pong ball photos and visually similar negatives, "
        "applied EXIF orientation, resized images, derived approximate boxes from crop metadata.\n"
        "The public positive images show the same physical ball. The splits use different scenes.\n",
        encoding="utf-8",
    )
    print(f"数据配置：{root / 'data.yaml'}")


if __name__ == "__main__":
    main()
