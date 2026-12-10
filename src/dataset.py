
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri"
    / "metadata.csv"
)

CLASS_NAMES = [
    "Meningioma",
    "Glioma",
    "Tumor hipofisario",
]


class BrainMRIDataset(Dataset):
    def __init__(self, split):
        if split not in ("train", "val", "test"):
            raise ValueError(
                "Split deve ser train, val ou test."
            )

        self.split = split
        self.records = []

        with open(
            METADATA_PATH,
            newline="",
            encoding="utf-8"
        ) as file:
            reader = csv.DictReader(file)

            for row in reader:
                if row["split"] == split:
                    self.records.append(row)

        if not self.records:
            raise ValueError(
                f"Nenhuma imagem encontrada: {split}"
            )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image_path = (
            PROJECT_ROOT / record["image_path"]
        )

        with Image.open(image_path) as image:
            image = image.convert("L")
            pixels = np.array(
                image,
                dtype=np.float32
            )

        pixels /= 255.0

        image_tensor = (
            torch.from_numpy(pixels)
            .unsqueeze(0)
        )

        label = int(record["label"])

        return image_tensor, label


def create_dataloaders(batch_size=8):
    train_dataset = BrainMRIDataset("train")
    val_dataset = BrainMRIDataset("val")
    test_dataset = BrainMRIDataset("test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader
