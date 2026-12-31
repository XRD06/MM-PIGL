"""Paired M4-SAR data, using optical-coordinate quadrilaterals throughout."""

import warnings
from pathlib import Path

import cv2
import numpy as np
from ultralytics.data.augment import Compose, CopyPaste, MixUp, Mosaic, RandomFlip
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.ops import segments2boxes

from .augment import PairedAffine, PairedFormat, PairedHSV, PairedLetterBox
from .model import NAMES


def index_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    items = {}
    for path in folder.iterdir():
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}:
            continue
        if path.stem in items:
            raise ValueError(f"Duplicate image stem in {folder}: {path.stem}")
        items[path.stem] = str(path)
    if not items:
        raise ValueError(f"No images in {folder}")
    return items


def annotations(path):
    rows = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 5), np.float32), []
    if any(len(row) != 9 for row in rows):
        raise ValueError("Expected class and four normalized vertices")
    a = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(a).all() or not np.isin(a[:, 0], list(NAMES)).all():
        raise ValueError("Non-finite label or unknown class")
    segments = list(a[:, 1:].reshape(-1, 4, 2))
    boxes = np.concatenate((a[:, :1], segments2boxes(segments)), axis=1)
    # Native verification checks the enclosing xywh, before OBB fitting.
    if boxes[:, 1:].max() > 1 or boxes.min() < 0:
        raise ValueError("Out-of-range box")
    keep = np.unique(boxes, axis=0, return_index=True)[1]
    if len(keep) != len(boxes):
        boxes = boxes[keep]
        segments = [segments[i] for i in keep]
    return boxes, segments


class Pairs(YOLODataset):
    def __init__(self, root, split, batch=1, size=512, mosaic=0.0, limit=None):
        if split not in {"train", "val", "test"}:
            raise ValueError(split)
        self.root = Path(root).resolve()
        self.split = split
        self.mosaic = mosaic
        self.limit = limit
        self.sar = index_images(self.root / "sar/images" / split)
        training = split == "train"
        super().__init__(
            img_path=str(self.root / "optical/images" / split),
            imgsz=size,
            batch_size=batch,
            augment=training,
            rect=not training,
            cache=False,
            stride=32,
            pad=0.0 if training else 0.5,
            task="obb",
            data={"names": NAMES, "nc": len(NAMES)},
        )

    def get_img_files(self, img_path):
        optical = index_images(Path(img_path))
        missing = set(optical) ^ set(self.sar)
        if missing:
            raise ValueError(f"Unpaired optical/SAR stems: {sorted(missing)[:5]}")
        return sorted(optical.values())[: self.limit]

    def get_labels(self):
        labels = []
        for name in self.im_files:
            path = self.root / "optical/labels" / self.split / (Path(name).stem + ".txt")
            try:
                boxes, segments = annotations(path)
            except ValueError as e:
                warnings.warn(f"Skipping both images for {path}: {e}", stacklevel=2)
                continue
            labels.append(
                dict(
                    im_file=name,
                    shape=(512, 512),
                    cls=boxes[:, :1],
                    bboxes=boxes[:, 1:],
                    segments=segments,
                    keypoints=None,
                    normalized=True,
                    bbox_format="xywh",
                )
            )
        if not labels:
            raise ValueError("No valid pairs")
        self.im_files = [label["im_file"] for label in labels]
        return labels

    def load_image(self, i, rect_mode=True):
        if self.ims[i] is not None:
            return self.ims[i], self.im_hw0[i], self.im_hw[i]
        optical = Path(self.im_files[i])
        images = [cv2.imread(name) for name in (str(optical), self.sar[optical.stem])]
        if any(x is None or x.shape[:2] != (512, 512) for x in images):
            raise ValueError(f"Need readable paired 512 x 512 M4-SAR tiles for {optical}")
        if self.imgsz != 512:
            images = [cv2.resize(x, (self.imgsz, self.imgsz)) for x in images]
        image = np.concatenate(images, axis=2)
        if self.augment:
            self.ims[i], self.im_hw0[i], self.im_hw[i] = image, (512, 512), image.shape[:2]
            self.buffer.append(i)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                j = self.buffer.pop(0)
                self.ims[j] = self.im_hw0[j] = self.im_hw[j] = None
        return image, (512, 512), image.shape[:2]

    def build_transforms(self, hyp=None):
        size = self.imgsz
        if self.augment:
            pre = Compose(
                [
                    Mosaic(self, imgsz=size, p=self.mosaic),
                    CopyPaste(p=0.0),
                    PairedAffine(
                        degrees=0,
                        translate=0.1 if self.mosaic else 0.03,
                        scale=0.5 if self.mosaic else 0.1,
                        shear=0,
                        perspective=0,
                        pre_transform=PairedLetterBox((size, size)),
                    ),
                ]
            )
            transforms = [
                pre,
                MixUp(self, pre_transform=pre, p=0.0),
                PairedHSV(0.015, 0.7, 0.4),
                RandomFlip(p=0.0, direction="vertical"),
                RandomFlip(p=0.5, direction="horizontal"),
            ]
        else:
            transforms = [PairedLetterBox((size, size), scaleup=False)]
        return Compose(
            [*transforms, PairedFormat(bbox_format="xywh", normalize=True, return_obb=True, batch_idx=True)]
        )
