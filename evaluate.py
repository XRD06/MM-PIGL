"""Evaluate one MM-PIGL state dict on paired M4-SAR images."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from pigl.data import Pairs
from pigl.model import load_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from ultralytics.models.yolo.obb.val import OBBValidator


@torch.inference_mode()
def evaluate(model, dataset, batch=1, workers=0, fuse=False, progress=True, half=False):
    loader = DataLoader(
        dataset, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=dataset.collate_fn
    )
    model.eval()
    if half:
        model.half()
    if fuse:
        model.fuse(verbose=False)
    with TemporaryDirectory() as folder:
        validator = OBBValidator(
            save_dir=Path(folder),
            args=dict(
                task="obb",
                mode="val",
                imgsz=dataset.imgsz,
                split=dataset.split,
                conf=0.001,
                iou=0.7,
                max_det=300,
                plots=False,
                save_json=False,
                half=half,
                rect=True,
            ),
        )
        validator.device = next(model.parameters()).device
        validator.data = dataset.data
        validator.dataloader = loader
        validator.training = False
        validator.init_metrics(model)
        for i, records in enumerate(tqdm(loader, desc=dataset.split, disable=not progress)):
            validator.batch_i = i
            records = validator.preprocess(records)
            predictions = validator.postprocess(model(records["img"]))
            validator.update_metrics(predictions, records)
        if validator.seen != len(dataset):
            raise RuntimeError("Validation did not visit every paired sample")
        validator.get_stats()
        return validator.metrics.box


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="M4-SAR root containing optical/ and sar/")
    p.add_argument("--weights", type=Path, default=Path("weights/mm-pigl.safetensors"))
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument(
        "--limit", type=int, help="Restrict the input to the first N paired file names for a smoke test"
    )
    a = p.parse_args()
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    model = load_model(a.weights, a.device)
    dataset = Pairs(a.data, a.split, a.batch, limit=a.limit)
    metrics = evaluate(model, dataset, a.batch, a.workers, fuse=True)
    label = "smoke subset" if a.limit else a.split
    print(
        f"{label} | {len(dataset)} pairs | ProbIoU AP50 {metrics.map50:.6f}  AP75 {metrics.map75:.6f}  mAP50-95 {metrics.map:.6f}"
    )


if __name__ == "__main__":
    main()
