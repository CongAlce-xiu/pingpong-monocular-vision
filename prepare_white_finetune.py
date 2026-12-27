"""将实拍白球和公开训练照片整理为本轮微调使用的 YOLO 数据集。"""

import argparse
import csv
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


# 同一组连拍留在同一侧。编号对应相机原图文件名中的时间。
VALIDATION_SEQUENCES = (
    ("20261206_203700_084654", "20261206_203728_006751", "reflective_floor"),
    ("20261206_204038_298260", "20261206_204101_234757", "ball_and_earbud_case"),
    ("20261206_204433_349421", "20261206_204437_429734", "mouse_only"),
    ("20261206_204450_841807", "20261206_204507_598099", "earbud_case_closeups"),
    ("20261206_204751_059803", "20261206_204808_619845", "two_balls_and_mouse"),
)


def copy_sample(image, label, dataset, split, source, scene):
    name = image.stem if source == "webcam" else f"{source}_{image.stem}"
    image_name = name + image.suffix.lower()
    copyfile(image, dataset / "images" / split / image_name)
    copyfile(label, dataset / "labels" / split / f"{name}.txt")
    count = sum(bool(line.strip()) for line in label.read_text(encoding="utf-8").splitlines())
    return split, source, image_name, scene, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=Path("datasets/white_ball_finetune"))
    parser.add_argument("--public", type=Path, default=Path("datasets/public_white"))
    parser.add_argument("--out", type=Path, default=Path("datasets/mixed"))
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"输出目录已存在：{out}")

    images = sorted((args.captures / "images").glob("*/webcam_*.png"))
    if not images:
        parser.error(f"实拍目录内没有 PNG 图片：{args.captures}")
    filenames = {image.stem.removeprefix("webcam_") for image in images}
    if not all(start in filenames and end in filenames for start, end, _ in VALIDATION_SEQUENCES):
        parser.error("实拍图片缺少本轮验证序列的起止帧")

    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(prefix=".white_finetune_", dir=out.parent) as temp:
        dataset = Path(temp) / out.name
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (dataset / kind / split).mkdir(parents=True)

        for image in images:
            scene = next((tag for start, end, tag in VALIDATION_SEQUENCES if start <= image.stem.removeprefix("webcam_") <= end), "")
            split = "val" if scene else "train"
            label = args.captures / "labels" / image.parent.name / image.with_suffix(".txt").name
            rows.append(copy_sample(image, label, dataset, split, "webcam", scene))

        public_paths = (args.public / "train.txt").read_text(encoding="utf-8").splitlines()
        for entry in filter(str.strip, public_paths):
            image = args.public / entry.strip()
            label = args.public / "labels" / "train" / image.with_suffix(".txt").name
            rows.append(copy_sample(image, label, dataset, "train", "public", ""))

        with (dataset / "split.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("split", "source", "image", "scene", "ball_count"))
            writer.writerows(rows)
        (dataset / "data.yaml").write_text(
            "train: images/train\nval: images/val\nnames:\n  0: ping_pong_ball\n", encoding="utf-8"
        )
        copyfile(args.public / "SOURCE.txt", dataset / "PUBLIC_SOURCE.txt")
        dataset.rename(out)

    for split, source in (("train", "webcam"), ("train", "public"), ("val", "webcam")):
        counts = [count for row_split, row_source, _, _, count in rows if (row_split, row_source) == (split, source)]
        print(f"{split} {source}: {len(counts)} images, {counts.count(0)} negatives, {sum(counts)} balls")


if __name__ == "__main__":
    main()
