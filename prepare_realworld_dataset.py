"""
Prepare a real-world clothing dataset for the 10 Fashion-MNIST-compatible labels.

Recommended source dataset:
  Fashion Product Images (Small) from Kaggle:
  https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

Expected raw layout after download/extract:
  data/realworld/styles.csv
  data/realworld/images/<id>.jpg

Output layout:
  data/prepared/
    T-shirt_top/
    Trouser/
    Pullover/
    Dress/
    Coat/
    Sandal/
    Shirt/
    Sneaker/
    Bag/
    Ankle_boot/
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from classifier_config import CLASS_NAMES, PREPARED_DATASET_DIR, REALWORLD_DATASET_DIR


CLASS_DIR_NAMES = {label: label.replace("/", "_").replace(" ", "_") for label in CLASS_NAMES}

ARTICLE_TYPE_TO_CLASS = {
    "Tshirts": "T-shirt/top",
    "Tops": "T-shirt/top",
    "Tunics": "T-shirt/top",
    "Shirts": "Shirt",
    "Casual Shoes": "Sneaker",
    "Sports Shoes": "Sneaker",
    "Sneakers": "Sneaker",
    "Formal Shoes": "Sneaker",
    "Heels": "Sandal",
    "Sandals": "Sandal",
    "Flip Flops": "Sandal",
    "Flats": "Sandal",
    "Handbags": "Bag",
    "Backpacks": "Bag",
    "Laptop Bag": "Bag",
    "Duffel Bag": "Bag",
    "Clutches": "Bag",
    "Dresses": "Dress",
    "Kurtas": "Dress",
    "Jeans": "Trouser",
    "Track Pants": "Trouser",
    "Trousers": "Trouser",
    "Shorts": "Trouser",
    "Leggings": "Trouser",
    "Sweaters": "Pullover",
    "Sweatshirts": "Pullover",
    "Jackets": "Coat",
    "Blazers": "Coat",
    "Rain Jacket": "Coat",
    "Waistcoat": "Coat",
}

SUBCATEGORY_TO_CLASS = {
    "Shoes": "Sneaker",
    "Sandal": "Sandal",
    "Bags": "Bag",
    "Topwear": "Shirt",
    "Bottomwear": "Trouser",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=REALWORLD_DATASET_DIR)
    parser.add_argument("--out", type=Path, default=PREPARED_DATASET_DIR)
    parser.add_argument("--limit-per-class", type=int, default=2500)
    parser.add_argument("--copy", action="store_true", help="Copy instead of hard-linking images.")
    args = parser.parse_args()

    styles_path = args.source / "styles.csv"
    image_dir = args.source / "images"
    if not styles_path.exists() or not image_dir.exists():
        raise SystemExit(
            "Dataset not found. Put Kaggle Fashion Product Images Small under "
            f"{args.source} with styles.csv and images/."
        )

    prepare_dataset(styles_path, image_dir, args.out, args.limit_per_class, copy=args.copy)


def prepare_dataset(
    styles_path: Path,
    image_dir: Path,
    out_dir: Path,
    limit_per_class: int,
    *,
    copy: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for label in CLASS_NAMES:
        (out_dir / CLASS_DIR_NAMES[label]).mkdir(exist_ok=True)

    counts: Counter[str] = Counter()
    skipped = 0

    with open(styles_path, newline="", encoding="utf-8", errors="ignore") as file:
        reader = csv.DictReader(file)
        for row in reader:
            label = map_row_to_class(row)
            if label is None:
                skipped += 1
                continue
            if counts[label] >= limit_per_class:
                continue

            source_image = image_dir / f"{row['id']}.jpg"
            if not source_image.exists():
                skipped += 1
                continue

            target = out_dir / CLASS_DIR_NAMES[label] / source_image.name
            if target.exists():
                counts[label] += 1
                continue

            if copy:
                shutil.copy2(source_image, target)
            else:
                try:
                    target.hardlink_to(source_image)
                except OSError:
                    shutil.copy2(source_image, target)
            counts[label] += 1

    print("Prepared real-world dataset:")
    for label in CLASS_NAMES:
        print(f"  {label:12s} {counts[label]:5d}")
    print(f"Skipped/unmapped rows: {skipped}")
    print(f"Output: {out_dir}")


def map_row_to_class(row: dict[str, str]) -> str | None:
    article_type = clean(row.get("articleType"))
    subcategory = clean(row.get("subCategory"))
    product_name = clean(row.get("productDisplayName"))
    lower_name = product_name.lower()

    if "boot" in lower_name and article_type in {"Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats"}:
        return "Ankle boot"

    if article_type in ARTICLE_TYPE_TO_CLASS:
        return ARTICLE_TYPE_TO_CLASS[article_type]

    if subcategory in SUBCATEGORY_TO_CLASS:
        mapped = SUBCATEGORY_TO_CLASS[subcategory]
        if mapped == "Shirt" and "tshirt" in lower_name:
            return "T-shirt/top"
        return mapped

    return None


def clean(value: str | None) -> str:
    return (value or "").strip()


if __name__ == "__main__":
    main()
