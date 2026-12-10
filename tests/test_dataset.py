import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import src.dataset as dataset_module
from src.dataset import BrainMRIDataset


class TestBrainMRIDataset(unittest.TestCase):
    def test_invalid_split_raises_value_error(self):
        with self.assertRaises(ValueError):
            BrainMRIDataset("invalid")

    def test_loads_and_normalizes_image(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "image.png"
            metadata_path = root / "metadata.csv"

            pixels = np.array([[0, 255], [128, 64]], dtype=np.uint8)
            Image.fromarray(pixels).save(image_path)

            with metadata_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file, fieldnames=["split", "image_path", "label"]
                )
                writer.writeheader()
                writer.writerow({
                    "split": "train",
                    "image_path": "image.png",
                    "label": "1",
                })

            with patch.object(dataset_module, "PROJECT_ROOT", root), \
                 patch.object(dataset_module, "METADATA_PATH", metadata_path):
                dataset = BrainMRIDataset("train")
                image, label = dataset[0]

            expected = torch.tensor(
                [[[0.0, 1.0], [128 / 255, 64 / 255]]]
            )
            self.assertEqual(len(dataset), 1)
            self.assertEqual(label, 1)
            torch.testing.assert_close(image, expected)


if __name__ == "__main__":
    unittest.main()
