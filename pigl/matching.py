from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


@dataclass
class LocalMatchResult:
    """Offset probabilities and valid support on the descriptor grid."""

    probabilities: Tensor
    valid: Tensor
    offsets: list[tuple[int, int]]


@dataclass
class PhaseMatcherConfig:
    """All transform-independent and transform-specific screening settings."""

    transform: str = "radon"
    window_size: int = 4
    hop_size: int = 2
    max_coeffs: int = 256
    eps: float = 1e-6
    magnitude_power: float = 0.5
    transform_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CachedTransform(nn.Module):
    def __init__(self, method: str, cache_constants: bool = False):
        super().__init__()
        if method != "radon":
            raise ValueError("unknown fixed descriptor method")
        self.method = method
        self.cache_constants = bool(cache_constants)
        # Constants are deliberately non-persistent. Keys include device,
        # dtype and K so module moves, AMP and EMA/half copies cannot reuse an
        # incompatible tensor. Forward results are never cached.
        self._constant_cache = {}

    def set_cache_constants(self, enabled: bool):
        self.cache_constants = bool(enabled)
        if not self.cache_constants:
            self._constant_cache.clear()

    def _constant(self, name, x, k, factory):
        if not self.cache_constants:
            return factory()
        key = (name, x.device.type, x.device.index, x.dtype, int(k))
        value = self._constant_cache.get(key)
        if value is None:
            value = factory().detach()
            self._constant_cache[key] = value
        return value

    def _apply(self, fn):
        self._constant_cache.clear()
        return super()._apply(fn)


class ScaleRadonTransform(CachedTransform):
    """Eight non-DC Radon coefficients/channel; explicitly support K3 and K5."""

    def forward(self, patches):
        x = patches.float()
        b, length, channels, k, width = x.shape
        if k not in (3, 5) or width != k:
            raise ValueError(f"Unsupported Radon patch: {tuple(x.shape)}")
        window = self._constant(
            "hamming2d",
            x,
            k,
            lambda: (lambda h: h[:, None] * h[None, :])(
                torch.hamming_window(k, periodic=False, device=x.device, dtype=x.dtype)
            ),
        )
        mu = (x * window).sum((-2, -1), keepdim=True) / window.sum()
        xw = (x - mu) * window
        flat = xw.reshape(b * length * channels, 1, k, k)
        coefficients = []
        for angle in range(8):

            def factory(angle=angle):
                theta = math.pi * angle / 8
                cs, sn = math.cos(theta), math.sin(theta)
                affine = x.new_tensor([[cs, -sn, 0.0], [sn, cs, 0.0]]).unsqueeze(0)
                return F.affine_grid(affine, (1, 1, k, k), align_corners=False)

            grid = self._constant("radon_grid_" + str(angle), x, k, factory)
            rotated = F.grid_sample(
                flat,
                grid.expand(flat.shape[0], -1, -1, -1),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            projection = rotated.sum(-2) / math.sqrt(k)
            projection = projection - projection.mean(-1, keepdim=True)
            z = torch.fft.rfft(projection, dim=-1, norm="ortho")
            coefficients.append(z[..., 1].reshape(b, length, channels))
        return torch.stack(coefficients, dim=-1).flatten(-2)


class PhaseMatcher(nn.Module):
    CHECKPOINT_MODES = {"all", "matching", "none"}

    def __init__(self, cfg: PhaseMatcherConfig):
        super().__init__()
        if cfg.window_size < 2:
            raise ValueError("window_size must be >= 2")
        if cfg.hop_size < 1 or cfg.hop_size > cfg.window_size:
            raise ValueError("hop_size must be in [1, window_size]")
        if cfg.max_coeffs < 1:
            raise ValueError("max_coeffs must be positive")
        self.cfg = cfg

    @staticmethod
    def _normalize_feature(x: Tensor, eps: float) -> Tensor:
        # Per-channel spatial normalization removes modality-specific scale and offset.
        mean = x.mean(dim=(-2, -1), keepdim=True)
        var = x.var(dim=(-2, -1), keepdim=True, unbiased=False)
        return (x - mean) * torch.rsqrt(var + eps)

    def _coherence(self, optical: Tensor, sar: Tensor) -> Tensor:
        """Magnitude-reliability-weighted circular phase coherence."""
        ao = optical.abs()
        ass = sar.abs()

        # 为 backward 建立与描述子幅值相关的安全下界。
        # detach 避免模型通过调整 floor 逃避相位约束。
        floor_o = (ao.mean(dim=-1, keepdim=True).detach() * 1e-3).clamp_min(self.cfg.eps)

        floor_s = (ass.mean(dim=-1, keepdim=True).detach() * 1e-3).clamp_min(self.cfg.eps)

        safe_ao = torch.maximum(ao, floor_o)
        safe_as = torch.maximum(ass, floor_s)

        # backward 使用稳定分母
        uo_safe = optical / safe_ao
        us_safe = sar / safe_as

        # Keep the forward values while bounding gradients at low energy.
        with torch.no_grad():
            uo_forward = optical / ao.clamp_min(self.cfg.eps)
            us_forward = sar / ass.clamp_min(self.cfg.eps)

        # Straight-through:
        # forward 取原值，backward 使用稳定表达式
        uo = uo_safe + (uo_forward - uo_safe.detach())
        us = us_safe + (us_forward - us_safe.detach())

        product = ao * ass

        # 先截断再做分数幂，避免sqrt(0)的无穷梯度
        reliability_safe = product.clamp_min(self.cfg.eps * self.cfg.eps).pow(self.cfg.magnitude_power)

        with torch.no_grad():
            reliability_forward = product.clamp_min(0.0).pow(self.cfg.magnitude_power)

        reliability = reliability_safe + (reliability_forward - reliability_safe.detach())

        reliability_floor = reliability_forward.mean(dim=-1, keepdim=True) * 1e-3

        valid = reliability_forward >= reliability_floor

        reliability = torch.where(
            valid,
            reliability,
            torch.zeros_like(reliability),
        )

        phase_product = (uo * us.conj()).real

        numerator = (reliability * phase_product).sum(dim=-1)

        denominator = reliability.sum(dim=-1).clamp_min(self.cfg.eps)

        coherence = numerator / denominator

        return coherence.clamp(-1.0, 1.0)

    @staticmethod
    def offsets(radius: int) -> list[tuple[int, int]]:
        return [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]

    def local_distribution(
        self,
        optical: Tensor,
        sar: Tensor,
        search_radius: int,
        temperature: float = 0.15,
    ) -> LocalMatchResult:
        """Build a probability distribution over local SAR offsets.

        Normalization is over valid offsets at the same query location.
        """
        if search_radius < 0:
            raise ValueError("search_radius must be non-negative")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        phase_scores, valid, offsets = self.local_scores(optical, sar, search_radius)
        logits = phase_scores
        # -1e4 is finite in fp16 and makes invalid candidates negligible.
        masked_logits = logits.masked_fill(~valid, -1.0e4)
        probabilities = torch.softmax(masked_logits / temperature, dim=1)
        probabilities = probabilities * valid.to(probabilities.dtype)
        probabilities = probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(self.cfg.eps)

        return LocalMatchResult(probabilities, valid, offsets)

    def set_execution(self, chunk_budget, checkpoint_mode, cache_constants):
        chunk_budget = int(chunk_budget)
        if chunk_budget not in {4096, 8192, 16384}:
            raise ValueError("chunk_budget must be one of 4096, 8192, 16384")
        if checkpoint_mode not in self.CHECKPOINT_MODES:
            raise ValueError(f"checkpoint_mode must be one of {sorted(self.CHECKPOINT_MODES)}")
        if not isinstance(cache_constants, bool):
            raise TypeError("cache_constants must be bool")
        self.chunk_budget = chunk_budget
        self.checkpoint_mode = checkpoint_mode
        self.transform.set_cache_constants(cache_constants)

    def encode(self, feature):
        # Normalize over the complete feature map exactly as Radon does.
        # Only independent patch transforms are chunked, after normalization.
        x = self._normalize_feature(feature.float(), self.cfg.eps)
        patches, grid_shape = self._patches(x)
        chunk_windows = max(1, self.chunk_budget // patches.shape[0])
        chunks = []
        for start in range(0, patches.shape[1], chunk_windows):
            part = patches[:, start : start + chunk_windows]
            if self.checkpoint_mode == "all" and torch.is_grad_enabled() and part.requires_grad:
                z = checkpoint(self.transform, part, use_reentrant=False)
            else:
                z = self.transform(part)
            chunks.append(z)
        z = self._balance_coefficients(torch.cat(chunks, dim=1))
        expected = feature.shape[1] * 8
        if z.shape[-1] != expected:
            raise ValueError(f"Expected eight coefficients per channel: {expected}, got {z.shape[-1]}")
        if not torch.is_complex(z):
            raise TypeError("Radon descriptors must be complex")
        return z, grid_shape

    def _patches(self, x):
        b, c, h, w = x.shape
        k = self.cfg.window_size
        p = k // 2
        if min(h, w) <= p:
            raise ValueError("feature map too small for reflection padding")
        x = F.pad(x, (p, p, p, p), mode="reflect")
        patches = F.unfold(x, kernel_size=k, stride=1)
        patches = patches.transpose(1, 2).reshape(b, h * w, c, k, k)
        return patches - patches.mean((-2, -1), keepdim=True), (h, w)

    def _balance_coefficients(self, z):
        if z.shape[-1] > self.cfg.max_coeffs:
            raise ValueError("max_coeffs too small; do not silently subsample fixed frequency table")
        return z

    def local_scores(self, optical, sar, search_radius):
        zo, grid_o = self.encode(optical)
        zs, grid_s = self.encode(sar)
        if grid_o != grid_s or zo.shape != zs.shape:
            raise ValueError("Descriptor grid mismatch")
        b, _, d = zo.shape
        gh, gw = grid_o
        zo = zo.reshape(b, gh, gw, d)
        zs = zs.reshape(b, gh, gw, d)
        offsets = self.offsets(search_radius)
        scores = []
        masks = []
        group_size = 5
        for start in range(0, len(offsets), group_size):
            group = tuple(offsets[start : start + group_size])

            def score(a, other, group=group):
                shifted = torch.stack(
                    [torch.roll(other, shifts=(-dy, -dx), dims=(1, 2)) for dy, dx in group], dim=1
                )
                return self._coherence(a.unsqueeze(1), shifted)

            if (
                self.checkpoint_mode in {"all", "matching"}
                and torch.is_grad_enabled()
                and (zo.requires_grad or zs.requires_grad)
            ):
                scores.append(checkpoint(score, zo, zs, use_reentrant=False))
            else:
                scores.append(score(zo, zs))
        for dy, dx in offsets:
            mask = torch.ones((gh, gw), device=zo.device, dtype=torch.bool)
            if dy > 0:
                mask[-dy:, :] = False
            elif dy < 0:
                mask[:-dy, :] = False
            if dx > 0:
                mask[:, -dx:] = False
            elif dx < 0:
                mask[:, :-dx] = False
            masks.append(mask)
        valid = torch.stack(masks, dim=0).unsqueeze(0).expand(b, -1, -1, -1)
        return torch.cat(scores, dim=1), valid, offsets


class ScalePhaseMatcher(PhaseMatcher):
    """Retain the frozen K5 math; generalize the centered K3 descriptor grid."""

    def __init__(self, window):
        if window not in (3, 5):
            raise ValueError(window)
        cfg = PhaseMatcherConfig(
            transform="radon",
            window_size=window,
            hop_size=1,
            max_coeffs=128,
            transform_kwargs={"angles": 8},
        )
        PhaseMatcher.__init__(self, cfg)
        self.transform = ScaleRadonTransform("radon", cache_constants=True)
        self.set_execution(16384, "all", True)
