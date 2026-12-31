# Ultralytics YOLO, AGPL-3.0. MM-PIGL rotated regression criterion.
import torch
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import (
    RotatedTaskAlignedAssigner,
    bbox2dist,
    dist2rbox,
    make_anchors,
)

from .geometry import GeometryRefinement, finite_backward_probiou


class RotatedBboxLoss(BboxLoss):
    """Criterion class for computing training losses during training."""

    def __init__(
        self,
        reg_max,
        use_frsiou=False,
        frsiou_lambda=0.3,
        frsiou_alpha=1.0,
        frsiou_nu=0.8,
        frsiou_history=5,
        frsiou_min_sem_weight=0.05,
        geometry_refinement_config=None,
    ):
        """Initialize the rotated bbox loss with optional FrSIoU weighting."""
        super().__init__(reg_max)
        self.use_frsiou = use_frsiou
        self.frsiou_lambda = float(frsiou_lambda)
        self.frsiou_alpha = float(frsiou_alpha)
        self.frsiou_nu = float(frsiou_nu)
        self.frsiou_min_sem_weight = float(frsiou_min_sem_weight)
        assert geometry_refinement_config is None or use_frsiou
        self.geometry_refinement = (
            GeometryRefinement(**geometry_refinement_config)
            if geometry_refinement_config is not None
            else None
        )

        history = max(int(frsiou_history), 1)
        coeffs = [1.0]
        for k in range(1, history + 1):
            coeffs.append(coeffs[-1] * (k - 1 - self.frsiou_nu) / k)
        self.register_buffer("frsiou_history_buf", torch.full((history,), 0.5, dtype=torch.float32))
        self.register_buffer("frsiou_coeffs", torch.tensor(coeffs, dtype=torch.float32))

    def _frsiou_fractional_trend(self, siou_mean):
        """Estimate the fractional trend term from the current and recent semantic-IoU means."""
        coeffs = self.frsiou_coeffs.to(device=siou_mean.device, dtype=siou_mean.dtype)
        history = self.frsiou_history_buf.to(device=siou_mean.device, dtype=siou_mean.dtype)
        trend = coeffs[0] * siou_mean + torch.dot(coeffs[1:], history)
        # Validation is read-only: model.loss explicitly propagates train/eval mode.
        if self.training:
            with torch.no_grad():
                self.frsiou_history_buf.copy_(torch.roll(self.frsiou_history_buf, shifts=1, dims=0))
                self.frsiou_history_buf[0].copy_(siou_mean.detach().to(self.frsiou_history_buf.dtype))
        return trend

    def forward(
        self,
        pred_dist,
        pred_bboxes,
        anchor_points,
        target_bboxes,
        target_scores,
        target_scores_sum,
        fg_mask,
        geometry_context=None,
    ):
        """TFLM and GARR in the main stage, plain ProbIoU during refinement."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = finite_backward_probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        if self.use_frsiou:
            target_quality = weight.clamp(0.0, 1.0)
            semantic_score = target_quality.pow(self.frsiou_alpha).clamp(0.0, 1.0)
            semantic_weight = (1.0 - semantic_score).clamp_min(self.frsiou_min_sem_weight)
            siou = semantic_score + (1.0 - semantic_score) * iou.clamp(0.0, 1.0)

            with torch.no_grad():
                valid = weight.squeeze(-1) > 0
                siou_mean = siou[valid].mean() if valid.any() else siou.new_tensor(0.5)
                trend = self._frsiou_fractional_trend(siou_mean)
                frac_weight = torch.exp(-self.frsiou_lambda * trend).clamp(0.25, 4.0)

            loss_iou = (frac_weight * semantic_weight * (1.0 - iou) * weight).sum() / target_scores_sum
        else:
            loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        geometry = self.geometry_refinement
        if geometry is not None:
            if self.training and geometry.activation() > 0:
                assert geometry_context is not None
                auxiliary = geometry(
                    pred_bboxes[fg_mask],
                    target_bboxes[fg_mask],
                    geometry_context["strides"],
                    target_quality,
                    target_scores_sum,
                )
                loss_iou = loss_iou + geometry.coefficient() * auxiliary
        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(
                anchor_points, xywh2xyxy(target_bboxes[..., :4]), self.dfl_loss.reg_max - 1
            )
            loss_dfl = (
                self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask])
                * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class v8OBBLoss(v8DetectionLoss):
    """Calculates losses for object detection, classification, and box distribution in rotated YOLO models."""

    def __init__(self, model):
        """Initializes v8OBBLoss with model, assigner, and rotated bbox loss; note model must be de-paralleled."""
        super().__init__(model)
        self.assigner = RotatedTaskAlignedAssigner(topk=10, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = RotatedBboxLoss(
            self.reg_max,
            use_frsiou=getattr(self.hyp, "frsiou", False),
            frsiou_lambda=getattr(self.hyp, "frsiou_lambda", 0.3),
            frsiou_alpha=getattr(self.hyp, "frsiou_alpha", 1.0),
            frsiou_nu=getattr(self.hyp, "frsiou_nu", 0.8),
            frsiou_history=getattr(self.hyp, "frsiou_history", 5),
            frsiou_min_sem_weight=getattr(self.hyp, "frsiou_min_sem_weight", 0.05),
            geometry_refinement_config=dict(
                start=getattr(self.hyp, "geometry_refinement_start", 10),
                end=getattr(self.hyp, "geometry_refinement_end", 20),
                pixel_sigma=getattr(self.hyp, "geometry_refinement_pixel_sigma", 1.0),
                shape_weight=getattr(self.hyp, "geometry_refinement_shape_weight", 0.25),
                beta=getattr(self.hyp, "geometry_refinement_beta", 1.0),
                weight=getattr(self.hyp, "geometry_refinement_weight", 1.0),
            )
            if getattr(self.hyp, "geometry_refinement", False)
            else None,
        ).to(self.device)

    def preprocess(self, targets, batch_size, scale_tensor):
        """Preprocesses the target counts and matches with the input batch size to output a tensor."""
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 6, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), 6, device=self.device)
            for j in range(batch_size):
                matches = i == j
                n = matches.sum()
                if n:
                    bboxes = targets[matches, 2:]
                    bboxes[..., :4].mul_(scale_tensor)
                    out[j, :n] = torch.cat([targets[matches, 1:2], bboxes], dim=-1)
        return out

    def __call__(self, preds, batch):
        """Calculate and return the loss for the YOLO model."""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl
        feats, pred_angle = preds if isinstance(preds[0], list) else preds[1]
        batch_size = pred_angle.shape[0]  # batch size, number of masks, mask height, mask width
        pred_distri, pred_scores = torch.cat(
            [xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2
        ).split((self.reg_max * 4, self.nc), 1)

        # b, grids, ..
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_angle = pred_angle.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = (
            torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        )  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # targets
        try:
            batch_idx = batch["batch_idx"].view(-1, 1)
            targets = torch.cat((batch_idx, batch["cls"].view(-1, 1), batch["bboxes"].view(-1, 5)), 1)
            rw, rh = targets[:, 4] * imgsz[0].item(), targets[:, 5] * imgsz[1].item()
            targets = targets[(rw >= 2) & (rh >= 2)]  # filter rboxes of tiny size to stabilize training
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 5), 2)  # cls, xywhr
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        except RuntimeError as e:
            raise TypeError("Expected paired images and normalized quadrilateral labels.") from e

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri, pred_angle)  # xyxy, (b, h*w, 4)

        bboxes_for_assigner = pred_bboxes.clone().detach()
        # Only the first four elements need to be scaled
        bboxes_for_assigner[..., :4] *= stride_tensor
        target_labels, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            bboxes_for_assigner.type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            geometry_context = None
            geometry = self.bbox_loss.geometry_refinement
            if geometry is not None and self.bbox_loss.training and geometry.activation() > 0:
                geometry_context = dict(
                    strides=stride_tensor.squeeze(-1).expand(batch_size, -1)[fg_mask],
                )
            target_bboxes[..., :4] /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes,
                target_scores,
                target_scores_sum,
                fg_mask,
                geometry_context=geometry_context,
            )
        else:
            loss[0] += (pred_angle * 0).sum()
        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        return loss.sum() * batch_size, loss.detach()  # loss(box, cls, dfl)

    def bbox_decode(self, anchor_points, pred_dist, pred_angle):
        """
        Decode predicted object bounding box coordinates from anchor points and distribution.

        Args:
            anchor_points (torch.Tensor): Anchor points, (h*w, 2).
            pred_dist (torch.Tensor): Predicted rotated distance, (bs, h*w, 4).
            pred_angle (torch.Tensor): Predicted angle, (bs, h*w, 1).

        Returns:
            (torch.Tensor): Predicted rotated bounding boxes with angles, (bs, h*w, 5).
        """
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return torch.cat((dist2rbox(pred_dist, pred_angle, anchor_points), pred_angle), dim=-1)
