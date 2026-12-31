"""MM-PIGL training and late-stage refinement, for one host with one or more GPUs."""

import argparse
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import yaml
from evaluate import evaluate
from pigl.cmim import selective_scan_cuda
from pigl.data import Pairs
from pigl.model import MMPIGL, ROOT, load_model
from safetensors.torch import save_file
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm
from ultralytics.data.build import build_dataloader
from ultralytics.utils.torch_utils import ModelEMA, init_seeds


def recipe(stage):
    cfg = yaml.safe_load((ROOT / "configs/training.yaml").read_text())
    settings = cfg[stage]
    return SimpleNamespace(**{k: v for k, v in cfg.items() if k not in {"main", "refine"}}, **settings)


def initialize(device, probe=True):
    """Keep the shared backbone initialization independent of PMHA's extra layers."""
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.manual_seed(2026)
        shared = MMPIGL(shared_init=True, probe_device=device if probe else None)
        torch.manual_seed(12026)
        model = MMPIGL(probe_device=device if probe else None)
        state = model.state_dict()
        state.update(shared.state_dict())
        model.load_state_dict(state, strict=True)
    return model.to(device)


def optimizer(model, h):
    groups = [[], [], []]
    norms = tuple(v for k, v in vars(nn).items() if "Norm" in k and isinstance(v, type))
    for name, layer in model.named_modules():
        for key, param in layer.named_parameters(recurse=False):
            if "bias" in f"{name}.{key}":
                group = 0
            elif isinstance(layer, norms) or (".phase" in name and key == "gamma"):
                group = 2
            else:
                group = 1
            groups[group].append(param)
    return torch.optim.SGD(
        [
            dict(params=params, weight_decay=h.weight_decay if i == 1 else 0.0)
            for i, params in enumerate(groups)
        ],
        lr=h.lr0,
        momentum=h.momentum,
        nesterov=True,
    )


def schedule(opt, h, epoch, step, batches):
    warmup = max(round(h.warmup_epochs * batches), 100)
    progress = min(1.0, (epoch * batches + step) / warmup)
    lr = h.lr0 * ((1 - epoch / h.schedule) * (1 - h.lrf) + h.lrf)
    for i, g in enumerate(opt.param_groups):
        g["lr"] = lr * progress + (h.warmup_bias_lr if i == 0 else 0.0) * (1 - progress)
        if progress < 1 or epoch * batches + step == warmup:
            g["momentum"] = h.warmup_momentum * (1 - progress) + h.momentum * progress


def train_epoch(net, loader, opt, ema, scaler, h, epoch, device, world, primary):
    net.train()
    base = net.module if world > 1 else net
    geometry = base.criterion.bbox_loss.geometry_refinement
    if geometry is not None:
        geometry.set_epoch(epoch)
    if world > 1:
        loader.sampler.set_epoch(epoch)
    skips = 0
    for step, batch in enumerate(tqdm(loader, desc=f"Epoch {epoch + 1}/{h.epochs}", disable=not primary)):
        schedule(opt, h, epoch, step, len(loader))
        batch["img"] = batch["img"].to(device, non_blocking=True).float() / 255
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss, _ = net(batch)
            loss = loss * world
        if not loss.isfinite().all():
            raise FloatingPointError("Non-finite training objective")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        if not torch.isfinite(norm):
            if (
                not scaler.is_enabled()
                or skips >= 16
                or not any(p.grad is not None and not p.grad.isfinite().all() for p in net.parameters())
            ):
                raise FloatingPointError("Non-finite gradient norm")
            scaler.step(opt)
            scaler.update()
            skips += 1
            continue
        skips = 0
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema.update(net)


def save_weights(model, path, half=False):
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if half:
        state = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    temporary = path.with_suffix(".tmp")
    save_file(state, str(temporary))
    temporary.replace(path)


def run(args, rank, world, device):
    primary = rank == 0
    h = recipe(args.stage)
    if h.batch % world:
        raise ValueError("Global batch must be divisible by world size")
    batch = h.batch // world
    init_seeds(h.seed + (1 + rank if world > 1 else 0), deterministic=True)
    if primary:
        args.output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    model = initialize(device) if args.stage == "main" else load_model(args.init, device)
    model.args = h
    model.train()
    net = (
        DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True)
        if world > 1
        else model
    )
    train = Pairs(args.data, "train", batch, h.size, h.mosaic)
    loader = build_dataloader(train, batch, args.workers, shuffle=True, rank=rank if world > 1 else -1)
    validation = Pairs(args.data, "val", batch, h.size) if primary else None
    ema = ModelEMA(net) if primary else None
    model.criterion = model.init_criterion()
    opt = optimizer(model, h)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=1024.0)
    best = -1.0
    for epoch in range(h.epochs):
        train_epoch(net, loader, opt, ema, scaler, h, epoch, device, world, primary)
        if primary:
            score = evaluate(ema.ema, validation, batch, args.workers, half=scaler.is_enabled()).fitness()
            ema.ema.float()
            if args.stage == "main" and epoch + 1 == h.epochs:
                save_weights(ema.ema, args.output / "epoch271.safetensors")
            elif args.stage == "refine" and score >= best:
                best = score
                save_weights(ema.ema, args.output / "best.safetensors", half=True)
        if world > 1:
            dist.barrier()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=["main", "refine"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New directory for this stage")
    p.add_argument("--init", type=Path, help="Epoch 271 EMA state for refinement")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if (args.stage == "refine") != (args.init is not None):
        p.error("Supply --init only and always for refinement")
    if not torch.cuda.is_available() or selective_scan_cuda is None:
        p.error("Full training needs a CUDA GPU and the selective scan extension. See docs/training.md.")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=3))
    try:
        run(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
