"""Build the paper graph with the original layer indices and checkpoint keys."""

from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file
from torch import nn
from ultralytics.nn.modules import C2PSA, OBB, SPPF, C3k2, Concat, Conv
from ultralytics.nn.tasks import OBBModel
from ultralytics.utils.torch_utils import initialize_weights

from .cmim import CMIM
from .fusion import AFM, FAM_OPT, FAM_SAR, Add_GPT, SpatialGeometryAFM
from .loss import v8OBBLoss

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(enumerate(("bridge", "harbor", "oil_tank", "playground", "airport", "wind_turbine")))
BLOCKS = {
    t.__name__: t
    for t in (
        nn.Identity,
        FAM_OPT,
        FAM_SAR,
        Conv,
        C3k2,
        SPPF,
        CMIM,
        Add_GPT,
        SpatialGeometryAFM,
        C2PSA,
        Concat,
        OBB,
    )
}
BLOCKS["nn.Upsample"] = nn.Upsample


def graph(cfg, shared_init=False):
    """Resolve only operators used in MM-PIGL. Keep both input streams in optical-first order."""
    layers, channels, save = [], [], set()
    for i, (src, n, kind, values) in enumerate(cfg["backbone"] + cfg["head"]):
        inputs = src if isinstance(src, list) else [src]
        widths = [channels[j] if i else cfg["ch"] for j in inputs]
        width = widths[0]
        args = list(values)
        module = BLOCKS[kind]
        if module in (Conv, C3k2, SPPF, C2PSA):
            width = int(args[0] * cfg["width"])
            args = [widths[0], width, *args[1:]]
            if module in (C3k2, C2PSA):
                args.insert(2, max(round(n * cfg["depth"]), 1))
        elif module in (FAM_OPT, FAM_SAR):
            width = 3
        elif module in (CMIM, Add_GPT, SpatialGeometryAFM):
            args = [width, *args[1:]]
            if module is SpatialGeometryAFM and shared_init:
                module, args = AFM, [width]
        elif module is nn.Upsample:
            args[0] = None
        elif module is Concat:
            width = sum(widths)
        elif module is OBB:
            args = [cfg["nc"], args[1], widths]
        layer = module(*args)
        layer.i, layer.f, layer.type = i, src, module.__name__
        layer.np = sum(p.numel() for p in layer.parameters())
        layers.append(layer)
        save.update(j % i for j in inputs if j != -1)
        channels.append(width)
    return nn.Sequential(*layers), sorted(save)


class MMPIGL(OBBModel):
    def __init__(self, shared_init=False, probe_device=None):
        nn.Module.__init__(self)
        self.yaml = yaml.safe_load((ROOT / "configs/mm-pigl.yaml").read_text())
        self.model, self.save = graph(self.yaml, shared_init)
        self.names = NAMES.copy()
        self.nc = len(self.names)
        self.task = "obb"
        self.inplace = True
        self.end2end = False
        if probe_device is not None:
            # The original stride probe updates BatchNorm once before initialization.
            with torch.no_grad():
                self.to(probe_device)
                self(torch.zeros(1, 6, 640, 640, device=probe_device))
                self.cpu()
        self.stride = self.model[-1].stride = torch.tensor([8.0, 16.0, 32.0])
        self.model[-1].bias_init()
        initialize_weights(self)

    def forward(self, x, *args, **kwargs):
        image = x["img"] if isinstance(x, dict) else x
        if (
            image.ndim != 4
            or image.shape[1] != 6
            or image.shape[2] != image.shape[3]
            or image.shape[2] % 32
        ):
            raise ValueError("Expected optical RGB + SAR RGB, square side divisible by 32")
        return super().forward(x, *args, **kwargs)

    def init_criterion(self):
        return v8OBBLoss(self)


def load_model(path, device="cpu"):
    model = MMPIGL()
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.to(device).float().eval()
