"""Dataset metadata and disjoint class-incremental splits."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets, transforms

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@dataclass(frozen=True)
class Protocol:
    dataset: str
    initial: int
    increment: int
    order_seed: int
    batch_size: int

    def boundaries(self, num_classes: int) -> list[int]:
        if not 2 <= self.initial <= num_classes or self.increment < 2:
            raise ValueError("Each task must contain at least two classes.")
        ends = [*range(self.initial, num_classes, self.increment), num_classes]
        if len(ends) > 1 and ends[-1] - ends[-2] < 2:
            raise ValueError("The last task would contain just one class.")
        return ends


def load_protocols() -> dict[str, Protocol]:
    with (CONFIGS / "protocols.csv").open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        return {
            row["name"]: Protocol(
                row["dataset"],
                int(row["initial"]),
                int(row["increment"]),
                int(row["order_seed"]),
                int(row["batch_size"]),
            )
            for row in rows
        }


def metadata(dataset: str) -> tuple[list[str], list[str]]:
    labels = json.loads((CONFIGS / "labels.json").read_text(encoding="utf-8"))
    prompts = json.loads((CONFIGS / "templates.json").read_text(encoding="utf-8"))
    return labels[dataset], prompts[dataset]


def image_transform():
    # The reference implementation resizes both axes directly to 224.
    return transforms.Compose(
        [
            transforms.Resize((224, 224), transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )


def load_splits(root: Path, dataset: str, download: bool):
    folder = root / dataset
    transform = image_transform()
    if dataset == "cifar100":
        train = datasets.CIFAR100(folder, train=True, transform=transform, download=download)
        test = datasets.CIFAR100(folder, train=False, transform=transform, download=False)
    else:
        if download:
            raise ValueError("--download is only available for CIFAR-100.")
        train = datasets.ImageFolder(folder / "train", transform=transform)
        test = datasets.ImageFolder(folder / "test", transform=transform)
    if train.class_to_idx != test.class_to_idx:
        raise ValueError("The train and test folders must have exactly the same classes.")
    labels, templates = metadata(dataset)
    if len(train.classes) != len(labels):
        raise ValueError(
            f"Expected {len(labels)} classes in {folder}, found {len(train.classes)}. "
            "Check the benchmark subset against configs/labels.json."
        )
    return train, test, labels, templates


class ClassSubset(Dataset):
    """Select classes in arrival order and remap labels to global stream positions."""

    def __init__(self, dataset: Dataset, order: list[int], start: int, end: int):
        self.dataset = dataset
        groups = [[] for _ in order]
        for index, target in enumerate(dataset.targets):
            groups[target].append(index)
        self.samples = [
            (index, position) for position in range(start, end) for index in groups[order[position]]
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        source, target = self.samples[index]
        image, _ = self.dataset[source]
        return image, target


def class_order(num_classes: int, seed: int) -> list[int]:
    # The legacy RandomState generator preserves the benchmark permutations.
    return np.random.RandomState(seed).permutation(num_classes).tolist()
