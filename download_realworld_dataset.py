"""
Download the recommended real-world dataset with kagglehub.

This helper requires Kaggle access to be configured on the machine. If the
download fails because credentials are missing, create a Kaggle API token and
place it at %USERPROFILE%\\.kaggle\\kaggle.json, then run this again.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from classifier_config import REALWORLD_DATASET_DIR


DATASET_HANDLE = "paramaggarwal/fashion-product-images-small"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REALWORLD_DATASET_DIR)
    args = parser.parse_args()

    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("Install kagglehub first: python -m pip install kagglehub") from exc

    downloaded_path = Path(kagglehub.dataset_download(DATASET_HANDLE))
    args.out.mkdir(parents=True, exist_ok=True)

    copy_tree(downloaded_path, args.out)
    print(f"Downloaded {DATASET_HANDLE}")
    print(f"Source cache: {downloaded_path}")
    print(f"Project copy: {args.out}")


def copy_tree(source: Path, target: Path) -> None:
    for item in source.iterdir():
        destination = target / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(item, destination)


if __name__ == "__main__":
    main()

