"""Training of the ConvNeXt-T ensembles and storage of their logits."""

import copy
import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import numpy as np
import pandas as pd
import timm
import torch
from numpy.typing import ArrayLike
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits

from triage.config import DATA_DIR, RETRAINED_DIR
from triage.data import SplitRows, load_pixels, split_casting, split_ksdd2
from triage.predictions import NETWORKS

BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"
SEEDS = range(NETWORKS)
PREDICTION_BATCH_SIZE = 128

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    height: int
    width: int
    epochs: int
    quarter_turns: bool
    split: Callable[[pd.DataFrame], list[SplitRows]]
    batch_size: int = 32
    peak_learning_rate: float = 1e-4
    weight_decay: float = 0.05


CONFIGS = {
    "ksdd2": TrainingConfig(640, 224, epochs=25, quarter_turns=False, split=split_ksdd2),
    "casting": TrainingConfig(384, 384, epochs=20, quarter_turns=True, split=split_casting),
}


class Images(NamedTuple):
    """8-bit pixels and labels (1 = defective) on the training device."""

    pixels: Tensor
    labels: Tensor

    def select(self, rows: np.ndarray) -> "Images":
        return Images(self.pixels[rows], self.labels[rows])


def train(dataset: str) -> None:
    """Train an ensemble on every split and store its validation and test logits."""
    _make_deterministic()
    config = CONFIGS[dataset]
    index = pd.read_csv(DATA_DIR / f"{dataset}_index.csv")
    labels = index["label"].to_numpy(np.int8)
    images = load_images(index, config)
    splits = config.split(index)
    logger.info("%s: %d images on %s", dataset, len(labels), images.pixels.device)
    arrays: dict[str, ArrayLike] = {"n_splits": len(splits), "seeds": SEEDS}
    for i, rows in enumerate(splits):
        logger.info("%s: split %d of %d", dataset, i + 1, len(splits))
        training, validation, test = (images.select(part) for part in rows)
        networks = [train_network(training, validation, config, seed) for seed in SEEDS]
        arrays |= {
            f"val_logits_{i}": ensemble_logits(networks, validation.pixels),
            f"val_labels_{i}": labels[rows.val],
            f"test_ids_{i}": index["id"].iloc[rows.test].to_numpy(str),
            f"test_logits_{i}": ensemble_logits(networks, test.pixels),
            f"test_labels_{i}": labels[rows.test],
        }
    RETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RETRAINED_DIR / f"{dataset}_logits.npz", **arrays)


def _make_deterministic() -> None:
    """Make runs repeat bit for bit on the same hardware and versions."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)


def load_images(index: pd.DataFrame, config: TrainingConfig) -> Images:
    """All images on the GPU, or on the CPU if there is none."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pixels = load_pixels(index["path"], config.height, config.width)
    labels = index["label"].to_numpy(np.float32)
    return Images(torch.from_numpy(pixels).to(device), torch.from_numpy(labels).to(device))


def train_network(
    training: Images, validation: Images, config: TrainingConfig, seed: int
) -> nn.Module:
    """Fine-tune one network and keep the weights with the lowest validation loss."""
    torch.manual_seed(seed)
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=1)
    model.to(training.pixels.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.peak_learning_rate, weight_decay=config.weight_decay
    )
    steps = math.ceil(len(training.labels) / config.batch_size)
    schedule = partial(_learning_rate_factor, warmup=steps, total=config.epochs * steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    shuffler = torch.Generator().manual_seed(seed)

    best_loss, best_epoch, best_weights = math.inf, 0, {}
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(training.labels), generator=shuffler)
        for batch in order.split(config.batch_size):
            x = _augment(training.pixels[batch] / 255, config.quarter_turns)
            loss = binary_cross_entropy_with_logits(_forward(model, x), training.labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        logits = predict(model, validation.pixels)
        validation_loss = binary_cross_entropy_with_logits(logits, validation.labels).item()
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
    logger.info("seed %d: validation loss %.4f in epoch %d", seed, best_loss, best_epoch)
    model.load_state_dict(best_weights)
    return model


@torch.inference_mode()
def predict(model: nn.Module, pixels: Tensor) -> Tensor:
    model.eval()
    batches = pixels.split(PREDICTION_BATCH_SIZE)
    return torch.cat([_forward(model, batch / 255) for batch in batches])


def ensemble_logits(networks: list[nn.Module], pixels: Tensor) -> np.ndarray:
    """Logits with one row per network."""
    return torch.stack([predict(network, pixels) for network in networks]).cpu().numpy()


def _learning_rate_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up times a cosine decay to zero."""
    return min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * (step / total)))


def _augment(x: Tensor, quarter_turns: bool) -> Tensor:
    """Random flips, quarter turns of the whole batch and changes in contrast and brightness."""

    def uniform() -> Tensor:
        return torch.rand(len(x), 1, 1, 1, device=x.device)

    for dim in (-1, -2):
        x = torch.where(uniform() < 0.5, x.flip(dim), x)
    if quarter_turns:
        x = x.rot90(int(torch.randint(4, (1,))), dims=(-2, -1))
    contrast = 1 + 0.2 * (uniform() - 0.5)
    brightness = 0.2 * (uniform() - 0.5)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * contrast + mean + brightness).clamp(0, 1)


def _forward(model: nn.Module, x: Tensor) -> Tensor:
    """Logits in single precision; the network itself computes in bfloat16."""
    mean, std = (
        x.new_tensor(values).view(3, 1, 1)
        for values in (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
    )
    x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        return model(x).squeeze(1).float()
