"""Offline checks. Only synthetic imagery is created in a temporary directory."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from pigl.data import Pairs
from pigl.model import load_model
from torch.utils.data import DataLoader
from train import initialize, optimizer, recipe, save_weights, train_epoch


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        for split in ("train", "test"):
            for folder in ("optical/images", "optical/labels", "sar/images"):
                (self.root / folder / split).mkdir(parents=True)
            for stem in ("a", "b"):
                for modality, color in [("optical", (3, 44, 95)), ("sar", (16, 73, 127))]:
                    pixels = np.full((512, 512, 3), color, dtype=np.uint8)
                    cv2.circle(pixels, (256, 256), 60, (250, 250, 250), -1)
                    cv2.imwrite(str(self.root / modality / "images" / split / f"{stem}.png"), pixels)
                (self.root / "optical/labels" / split / f"{stem}.txt").write_text(
                    "0 0.3 0.3 0.7 0.3 0.7 0.7 0.3 0.7"
                )

    def test_pairing(self):
        ds = Pairs(self.root, "test")
        image = ds[0]["img"]
        self.assertEqual(tuple(image.shape), (6, 544, 544))
        self.assertEqual(image[:, 16, 16].tolist(), [95, 44, 3, 127, 73, 16])
        self.assertTrue((image[:, :16] == 114).all())
        (self.root / "optical/labels/test/a.txt").write_text("0 0 0")
        with self.assertWarns(UserWarning):
            filtered = Pairs(self.root, "test")
        self.assertEqual(len(filtered), 1)
        self.assertEqual(Path(filtered[0]["im_file"]).stem, "b")
        (self.root / "sar/images/test/b.png").unlink()
        with self.assertRaises(ValueError):
            Pairs(self.root, "test")

    def test_two_stages(self):
        device = torch.device("cpu")
        model = initialize(device, probe=False)
        self.assertEqual([layer.i for layer in model.model if hasattr(layer, "phase")], [32, 33, 34])
        ck = self.root / "weights.safetensors"
        for stage in ("main", "refine"):
            h = recipe(stage)
            model.train()
            model.args = h
            model.criterion = model.init_criterion()
            box = model.criterion.bbox_loss
            self.assertEqual(box.use_frsiou, stage == "main")
            ds = Pairs(self.root, "train", batch=2, size=96, mosaic=h.mosaic)
            loader = DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn)
            opt = optimizer(model, h)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            train_epoch(model, loader, opt, None, scaler, h, 20 if stage == "main" else 0, device, 1, False)
            self.assertTrue(torch.isfinite(model.model[32].phase.residual_adapter[-1].weight.grad).all())
            if stage == "main":
                self.assertEqual(box.geometry_refinement.coefficient(), 0.25)
                save_weights(model, ck)
                model = load_model(ck)
            else:
                self.assertIsNone(box.geometry_refinement)


if __name__ == "__main__":
    unittest.main()
