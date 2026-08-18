import pathlib

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision.datasets import FashionMNIST

from part2.model import build_transform

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DATA_DIR = REPO_ROOT / "data" / "fashion_mnist_raw"

VAL_SIZE = 6000  # >= 5000 required; stratified out of the 60,000-image train split


def load_datasets():
    """Returns (train_subset, val_subset, test_dataset) with a stratified val split
    carved out of the standard 60,000-image train split. Test split (10,000 images)
    is untouched/unmodified -- returned as-is for final evaluation only."""
    transform = build_transform()
    full_train = FashionMNIST(root=str(RAW_DATA_DIR), train=True, download=True, transform=transform)
    test_dataset = FashionMNIST(root=str(RAW_DATA_DIR), train=False, download=True, transform=transform)

    targets = np.array(full_train.targets)
    all_idx = np.arange(len(full_train))
    train_idx, val_idx = train_test_split(
        all_idx, test_size=VAL_SIZE, random_state=42, stratify=targets
    )

    train_subset = Subset(full_train, train_idx)
    val_subset = Subset(full_train, val_idx)
    return train_subset, val_subset, test_dataset
