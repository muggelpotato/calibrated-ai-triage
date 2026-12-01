"""Images, index files and training splits of the two data sets."""

import hashlib
import zipfile
from pathlib import PurePosixPath
from typing import Any, NamedTuple

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from triage.config import DATA_DIR
from triage.tables import write_table


class SplitRows(NamedTuple):
    """Rows of the index file in the training, validation and test set of one split."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def prepare() -> None:
    """Extract both archives and write the index files and the table of data checks."""
    ksdd2, casting = index_ksdd2(), index_casting()
    ksdd2.to_csv(DATA_DIR / "ksdd2_index.csv", index=False)
    casting.to_csv(DATA_DIR / "casting_index.csv", index=False)
    write_table("data_checks", {"ksdd2": _check_ksdd2(ksdd2), "casting": _check_casting(casting)})


def index_ksdd2() -> pd.DataFrame:
    """Images of the official split, defective if their mask is not empty."""
    files = _extract("KolektorSDD2.zip", "ksdd2", "*.png")
    # the archive also holds the masks (_GT) and a second copy of one image
    images = [file for file in files if not file.stem.endswith("_GT") and "(copy)" not in file.stem]
    return pd.DataFrame(
        {
            "id": [f"{image.parent.name}/{image.stem}" for image in images],
            "split": [image.parent.name for image in images],
            "path": [str(image) for image in images],
            "label": [int(_is_defective(image)) for image in images],
        }
    )


def index_casting() -> pd.DataFrame:
    """Images without augmentation, grouped by perceptual hash and label."""
    images = _extract("casting.zip", "casting", "casting_512x512/*/*.jpeg")
    index = pd.DataFrame(
        {
            "id": [image.stem for image in images],
            "path": [str(image) for image in images],
            "label": [int(image.parent.name == "def_front") for image in images],
        }
    )
    hashes = index["path"].map(_perceptual_hash)
    index["group"] = index.groupby([hashes, "label"], sort=False).ngroup()
    return index


def split_ksdd2(index: pd.DataFrame) -> list[SplitRows]:
    """Official split with a stratified 20% of the training images for validation."""
    labels = index["label"].to_numpy()
    development, test = (np.flatnonzero(index["split"] == part) for part in ("train", "test"))
    holdout = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    train, val = next(holdout.split(development, labels[development]))
    return [SplitRows(development[train], development[val], test)]


def split_casting(index: pd.DataFrame) -> list[SplitRows]:
    """Grouped five-fold cross-validation with a sixth of the training images for validation."""
    labels, groups = index["label"].to_numpy(), index["group"].to_numpy()
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    splits = []
    for fold, (development, test) in enumerate(folds.split(labels, labels, groups)):
        holdout = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=fold)
        train, val = next(holdout.split(development, labels[development], groups[development]))
        splits.append(SplitRows(development[train], development[val], test))
    return splits


def load_pixels(paths: pd.Series, height: int, width: int) -> np.ndarray:
    """Resized color images as 8-bit integers in the order image, channel, row, column."""
    pixels = np.empty((len(paths), 3, height, width), dtype=np.uint8)
    for i, path in enumerate(paths):
        with Image.open(DATA_DIR / path) as image:
            resized = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        pixels[i] = np.asarray(resized).transpose(2, 0, 1)
    return pixels


def _extract(archive: str, folder: str, pattern: str) -> list[PurePosixPath]:
    """Extract the matching files and return their paths in the data folder, sorted by name."""
    paths = []
    with zipfile.ZipFile(DATA_DIR / archive) as file:
        for member in file.infolist():
            source = PurePosixPath(member.filename)
            if source.match(pattern):
                path = PurePosixPath(folder, *source.parts[-2:])
                member.filename = str(path)  # the target of extract()
                file.extract(member, DATA_DIR)
                paths.append(path)
    return sorted(paths, key=lambda path: path.name)


def _is_defective(image: PurePosixPath) -> bool:
    with Image.open(DATA_DIR / image.with_stem(f"{image.stem}_GT")) as mask:
        return mask.getbbox() is not None


def _perceptual_hash(path: str) -> str:
    with Image.open(DATA_DIR / path) as image:
        return str(imagehash.phash(image))


def _check_ksdd2(index: pd.DataFrame) -> dict[str, Any]:
    counts = index.groupby("split", sort=False)["label"].agg(images="count", defective="sum")
    train, test = index["path"].map(_digest).groupby(index["split"], sort=False).agg(set)
    return {**counts.to_dict("index"), "exact_duplicates_across_splits": len(train & test)}


def _check_casting(index: pd.DataFrame) -> dict[str, Any]:
    group_sizes = index["group"].value_counts()
    return {
        "images": len(index),
        "defective": index["label"].sum(),
        "exact_duplicates": index["path"].map(_digest).duplicated().sum(),
        "groups": len(group_sizes),
        "images_in_shared_groups": group_sizes[group_sizes > 1].sum(),
    }


def _digest(path: str) -> str:
    return hashlib.sha256((DATA_DIR / path).read_bytes()).hexdigest()
