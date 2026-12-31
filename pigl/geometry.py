"""GARR with ground-truth whitening and finite training gradients for ProbIoU."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.utils.metrics import _get_covariance_matrix


class FiniteDeterminantSqrt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, product):
        root = product.sqrt()
        ctx.save_for_backward(product, root)
        return root

    @staticmethod
    def backward(ctx, grad_output):
        product, root = ctx.saved_tensors
        # In the degenerate region choose zero rather than sqrt'(0)=inf.
        # Input covariance is already clamped nonnegative by the original formula.
        dtype = torch.float64 if product.dtype == torch.float64 else torch.float32
        floor = 1e-7
        value = grad_output.to(dtype) / (2 * root.to(dtype).clamp_min(floor))
        gradient = torch.where(product.to(dtype) > floor**2, value, torch.zeros_like(value))
        return gradient.to(product.dtype)


def finite_backward_probiou(obb1, obb2, CIoU=False, eps=1e-7):
    """
    Calculate probabilistic IoU between oriented bounding boxes.

    Implements the algorithm from https://arxiv.org/pdf/2106.06072v1.pdf.

    Args:
        obb1 (torch.Tensor): Ground truth OBBs, shape (N, 5), format xywhr.
        obb2 (torch.Tensor): Predicted OBBs, shape (N, 5), format xywhr.
        CIoU (bool, optional): If True, calculate CIoU. Defaults to False.
        eps (float, optional): Small value to avoid division by zero. Defaults to 1e-7.

    Returns:
        (torch.Tensor): OBB similarities, shape (N,).

    Note:
        OBB format: [center_x, center_y, width, height, rotation_angle].
        If CIoU is True, returns CIoU instead of IoU.
    """
    x1, y1 = obb1[..., :2].split(1, dim=-1)
    x2, y2 = obb2[..., :2].split(1, dim=-1)
    a1, b1, c1 = _get_covariance_matrix(obb1)
    a2, b2, c2 = _get_covariance_matrix(obb2)

    t1 = (
        ((a1 + a2) * (y1 - y2).pow(2) + (b1 + b2) * (x1 - x2).pow(2))
        / ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps)
    ) * 0.25
    t2 = (((c1 + c2) * (x2 - x1) * (y1 - y2)) / ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2) + eps)) * 0.5
    t3 = (
        ((a1 + a2) * (b1 + b2) - (c1 + c2).pow(2))
        / (
            4
            * FiniteDeterminantSqrt.apply((a1 * b1 - c1.pow(2)).clamp_(0) * (a2 * b2 - c2.pow(2)).clamp_(0))
            + eps
        )
        + eps
    ).log() * 0.5
    bd = (t1 + t2 + t3).clamp(eps, 100.0)
    hd = (1.0 - (-bd).exp() + eps).sqrt()
    iou = 1 - hd
    if CIoU:  # only include the wh aspect ratio part
        w1, h1 = obb1[..., 2:4].split(1, dim=-1)
        w2, h2 = obb2[..., 2:4].split(1, dim=-1)
        v = (4 / math.pi**2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
        with torch.no_grad():
            alpha = v / (v - iou + (1 + eps))
        return iou - v * alpha  # CIoU
    return iou


class GeometryRefinement(nn.Module):
    def __init__(self, start=10, end=20, pixel_sigma=1.0, shape_weight=0.25, beta=1.0, weight=1.0):
        super().__init__()
        assert isinstance(start, int) and isinstance(end, int) and 0 <= start < end
        assert pixel_sigma > 0 and shape_weight >= 0 and beta > 0 and weight >= 0
        self.config = dict(
            start=start,
            end=end,
            pixel_sigma=float(pixel_sigma),
            shape_weight=float(shape_weight),
            beta=float(beta),
            weight=float(weight),
        )
        self.register_buffer("epoch", torch.tensor(0, dtype=torch.int64))

    def set_epoch(self, epoch):
        self.epoch.fill_(int(epoch))

    def activation(self):
        # The ramp reaches one at the configured end epoch. The loss scale is applied separately.
        e = int(self.epoch) + 1
        c = self.config
        return min(max((e - c["start"]) / (c["end"] - c["start"]), 0.0), 1.0)

    def coefficient(self):
        return self.config["weight"] * self.activation()

    @staticmethod
    def covariance(boxes):
        co, si = boxes[:, 4].cos(), boxes[:, 4].sin()
        a, b = boxes[:, 2].square() / 12, boxes[:, 3].square() / 12
        xx = co.square() * a + si.square() * b
        yy = si.square() * a + co.square() * b
        xy = co * si * (a - b)
        return torch.stack((xx, xy, xy, yy), -1).reshape(-1, 2, 2)

    def terms(self, pred_pixel, gt_pixel):
        assert pred_pixel.ndim == 2 and pred_pixel.shape == gt_pixel.shape and pred_pixel.shape[1] == 5
        dtype = torch.float64 if pred_pixel.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=pred_pixel.device.type, enabled=False):
            p = pred_pixel.to(dtype)
            g = gt_pixel.detach().to(dtype)
            assert torch.isfinite(g).all() and (g[:, 2:4] > 0).all(), "Invalid target geometry"
            valid = torch.isfinite(p).all(1) & (p[:, 2:4] > 0).all(1)
            # Do not turn native AMP skip behaviour into a new scoring exception.
            p = torch.where(valid[:, None], p, g)
            sigma = self.config["pixel_sigma"]
            co, si = g[:, 4].cos(), g[:, 4].sin()
            iw = (g[:, 2].square() / 12 + sigma**2).rsqrt()
            ih = (g[:, 3].square() / 12 + sigma**2).rsqrt()
            ax = co.square() * iw + si.square() * ih
            ay = si.square() * iw + co.square() * ih
            axy = co * si * (iw - ih)
            transform = torch.stack((ax, axy, axy, ay), -1).reshape(-1, 2, 2)
            error_center = (transform @ (p[:, :2] - g[:, :2]).unsqueeze(-1)).squeeze(-1)
            error_shape = (
                transform @ (self.covariance(p) - self.covariance(g)) @ transform.transpose(-1, -2)
            )
            beta = self.config["beta"]
            centre = F.smooth_l1_loss(
                error_center, torch.zeros_like(error_center), reduction="none", beta=beta
            ).mean(1)
            shape = F.smooth_l1_loss(
                error_shape, torch.zeros_like(error_shape), reduction="none", beta=beta
            ).mean((1, 2))
            ell = centre + self.config["shape_weight"] * shape
            # Invalid predictions contribute no new auxiliary penalty. Original FrSIoU still handles them.
            ell = ell * valid
            centre = centre * valid
            shape = shape * valid
            return dict(ell=ell, centre=centre, shape=shape, valid=valid)

    def forward(self, pred_normalized, gt_normalized, strides, quality, target_scores_sum):
        assert self.training and self.activation() > 0
        assert strides.ndim == 1 and len(strides) == len(pred_normalized)
        assert torch.isfinite(strides).all() and (strides > 0).all()
        dtype = torch.float64 if pred_normalized.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=pred_normalized.device.type, enabled=False):
            st = strides.detach().to(dtype)[:, None]
            p = torch.cat((pred_normalized[:, :4].to(dtype) * st, pred_normalized[:, 4:5].to(dtype)), 1)
            g = torch.cat(
                (gt_normalized.detach()[:, :4].to(dtype) * st, gt_normalized.detach()[:, 4:5].to(dtype)), 1
            )
            terms = self.terms(p, g)
            q = quality.detach().to(dtype).reshape(-1)
            assert q.numel() == len(p)
            q = torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0).clamp(0, 1)
            norm = torch.as_tensor(target_scores_sum, device=p.device, dtype=dtype).detach().clamp_min(1)
            weighted = q.square() * terms["ell"]
            auxiliary = weighted.sum() / norm
        return auxiliary
