import unittest

import torch

from src.model import BrainMRICNN


class TestBrainMRICNN(unittest.TestCase):
    def test_output_shape(self):
        model = BrainMRICNN()
        model.eval()

        images = torch.randn(2, 1, 128, 128)

        with torch.no_grad():
            output = model(images)

        self.assertEqual(output.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
