"""Content-preserving spatial/phase hints at P3, P4 and P5.

Only hint maps are resized. Optical/SAR values are never warped or resampled.
The phase statistic is a hypothesis, not calibrated correspondence confidence.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .matching import ScalePhaseMatcher


def _init_group_mean_projection(conv: nn.Conv2d) -> None:
    """Deterministic channel-group averaging, shared by optical and SAR."""
    with torch.no_grad():
        conv.weight.zero_()
        in_channels = conv.in_channels
        out_channels = conv.out_channels
        for output_index in range(out_channels):
            start = round(output_index * in_channels / out_channels)
            end = round((output_index + 1) * in_channels / out_channels)
            end = max(end, start + 1)
            conv.weight[output_index, start:end, 0, 0] = 1.0 / float(end - start)


LEVEL_SPECS = {
    3: dict(channels=256, stride=8, phase_pool=2, window=5, radius=2),
    4: dict(channels=256, stride=16, phase_pool=1, window=5, radius=2),
    5: dict(channels=512, stride=32, phase_pool=1, window=3, radius=1),
}


class SpatialGeometryBranch(nn.Module):
    def __init__(self, channels, level):
        super().__init__()
        if level not in LEVEL_SPECS or channels != LEVEL_SPECS[level]["channels"]:
            raise ValueError((channels, level))
        spec = LEVEL_SPECS[level]
        self.level, self.channels = int(level), int(channels)
        self.feature_stride = spec["stride"]
        self.phase_pool = spec["phase_pool"]
        self.search_radius = spec["radius"]
        self.method = "radon"
        self.match_mode = "spatial_phase_hints"
        self.raw_mode = "unaligned_content64_spatial8_phase8"
        self.temperature = 0.1
        self.max_strength = 0.5
        self.init_strength = 0.3 / math.sqrt(3)
        self.phase_gate_cap, self.phase_gate_initial = 0.25, 0.1
        self.optical_stem = nn.Conv2d(channels, 16, 1, bias=False)
        self.sar_stem = nn.Conv2d(channels, 16, 1, bias=False)
        _init_group_mean_projection(self.optical_stem)
        _init_group_mean_projection(self.sar_stem)
        self.shared_projection = nn.Conv2d(16, 16, 1, bias=False)
        with torch.no_grad():
            self.shared_projection.weight.copy_(torch.eye(16).view(16, 16, 1, 1))
        self.optical_norm, self.sar_norm = nn.GroupNorm(4, 16), nn.GroupNorm(4, 16)
        self.activation = nn.SiLU(inplace=False)
        self.matcher = ScalePhaseMatcher(spec["window"])
        # Fixed width also at P5: do not silently double its adapter capacity.
        self.residual_adapter = nn.Sequential(
            nn.Conv2d(80, 128, 1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, channels, 1, bias=False),
        )
        nn.init.zeros_(self.residual_adapter[-1].weight)
        self.phase_gate = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.phase_gate.weight)
        probability = self.phase_gate_initial / self.phase_gate_cap
        nn.init.constant_(self.phase_gate.bias, math.log(probability / (1 - probability)))
        self.gamma = nn.Parameter(
            torch.tensor([math.atanh(self.init_strength / self.max_strength)], dtype=torch.float32)
        )
        self.register_buffer(
            "scharr_x",
            torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]])[None, None] / 32.0,
        )
        self.register_buffer("scharr_y", self.scharr_x.transpose(-1, -2).clone())

    @property
    def effective_strength(self):
        return self.max_strength * torch.tanh(self.gamma.float())

    pack = staticmethod(lambda a, b: torch.cat((a, b, (a - b).abs(), a * b), 1))

    def probability_hints(self, p, valid, offsets):
        """Eight maps; displacement hint is excess over valid-uniform border bias.

        Raw expected offset is retained separately for geometric diagnostics.
        Peak/entropy/gap describe a distribution, not calibrated correctness.
        """
        n = valid.sum(1, keepdim=True).to(p.dtype)
        uniform = valid.to(p.dtype) / n.clamp_min(1)
        dy = p.new_tensor([o[0] for o in offsets])[None, :, None, None]
        dx = p.new_tensor([o[1] for o in offsets])[None, :, None, None]
        my, mx = (p * dy).sum(1, keepdim=True), (p * dx).sum(1, keepdim=True)
        vy = (p * (dy - my).square()).sum(1, keepdim=True)
        vx = (p * (dx - mx).square()).sum(1, keepdim=True)
        # Positive floor prevents sqrt'(0) infinities for a one-hot intervention.
        sy, sx = (vy + 1e-8).sqrt() / self.search_radius, (vx + 1e-8).sqrt() / self.search_radius
        peak = p.amax(1, keepdim=True)
        excess_peak = (peak - 1 / n) / (1 - 1 / n).clamp_min(1e-6)
        entropy = -(p * p.clamp_min(1e-8).log()).sum(1, keepdim=True) / n.clamp_min(2).log()
        center = p[:, offsets.index((0, 0)) : offsets.index((0, 0)) + 1]
        top = p.topk(2, dim=1).values
        gap = top[:, 0:1] - top[:, 1:2]
        hx = ((p - uniform) * dx).sum(1, keepdim=True) / self.search_radius
        hy = ((p - uniform) * dy).sum(1, keepdim=True) / self.search_radius
        hints = torch.cat((hx, hy, sx, sy, excess_peak, entropy, center, gap), 1)
        return hints

    def spatial_hints(self, op, sp):
        # Local edges, modality disagreement, energy and correlation.
        a, b = op.mean(1, keepdim=True), sp.mean(1, keepdim=True)

        def edge(x, k):
            return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k.to(x.dtype))

        return torch.cat(
            (
                edge(a, self.scharr_x),
                edge(a, self.scharr_y),
                edge(b, self.scharr_x),
                edge(b, self.scharr_y),
                (op - sp).abs().mean(1, keepdim=True),
                op.square().mean(1, keepdim=True),
                sp.square().mean(1, keepdim=True),
                (op * sp).mean(1, keepdim=True),
            ),
            1,
        ).tanh()

    def energy_support(self, optical, sar):
        k = self.matcher.cfg.window_size

        def variance(x):
            padded = F.pad(x.float(), (k // 2,) * 4, mode="reflect")
            mean = F.avg_pool2d(padded, k, 1)
            second = F.avg_pool2d(padded.square(), k, 1)
            return (second - mean.square()).clamp_min(0).mean(1, keepdim=True)

        # A validity fallback, never presented as a correctness probability.
        return ((variance(optical) > 1e-6) & (variance(sar) > 1e-6)).detach().float()

    def correction(self, optical, sar):
        if optical.shape != sar.shape or optical.ndim != 4 or optical.shape[1] != self.channels:
            raise ValueError("Optical/SAR shapes or channels differ")
        with torch.autocast(device_type=optical.device.type, enabled=False):
            dtype = self.shared_projection.weight.dtype
            op = self.activation(
                self.optical_norm(self.shared_projection(self.optical_stem(optical.to(dtype))))
            )
            sp = self.activation(self.sar_norm(self.shared_projection(self.sar_stem(sar.to(dtype)))))
            spatial = self.spatial_hints(op, sp)
            # Never pool the content pack or spatial cues.
            if self.phase_pool > 1:
                if op.shape[-2] % self.phase_pool or op.shape[-1] % self.phase_pool:
                    raise ValueError("P3 dimensions must be divisible by its phase pooling stride")
                po = F.avg_pool2d(op.float(), self.phase_pool, self.phase_pool)
                ps = F.avg_pool2d(sp.float(), self.phase_pool, self.phase_pool)
            else:
                po, ps = op.float(), sp.float()
            match = self.matcher.local_distribution(po, ps, self.search_radius, self.temperature)
            hints = self.probability_hints(match.probabilities, match.valid, match.offsets)
            support = self.energy_support(po, ps)
            if hints.shape[-2:] != op.shape[-2:]:
                hints = F.interpolate(hints, size=op.shape[-2:], mode="bilinear", align_corners=False)
                support = F.interpolate(support, size=op.shape[-2:], mode="nearest")
            gate = (
                self.phase_gate_cap
                * self.phase_gate(torch.cat((spatial, hints.to(dtype)), 1)).sigmoid().float()
            )
            gate = gate * support
            phase = hints * gate

            packed = torch.cat((self.pack(op, sp), spatial, phase.to(dtype)), 1)
            if packed.shape[1] != 80:
                raise AssertionError(packed.shape)
            raw = self.residual_adapter(packed).float()
            update = self.effective_strength * raw

        return update.to(optical.dtype)
