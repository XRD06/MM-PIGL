# Ultralytics YOLO, AGPL-3.0. Six-channel adaptations from the MM-PIGL training pipeline.
import math
import random

import cv2
import numpy as np
import torch
from ultralytics.data.augment import Format, LetterBox, RandomHSV, RandomPerspective


class PairedAffine(RandomPerspective):
    def affine_transform(self, img, border):
        # Center
        C = np.eye(3, dtype=np.float32)

        C[0, 2] = -img.shape[1] / 2  # x translation (pixels)
        C[1, 2] = -img.shape[0] / 2  # y translation (pixels)

        # Perspective
        P = np.eye(3, dtype=np.float32)
        P[2, 0] = random.uniform(-self.perspective, self.perspective)  # x perspective (about y)
        P[2, 1] = random.uniform(-self.perspective, self.perspective)  # y perspective (about x)

        # Rotation and Scale
        R = np.eye(3, dtype=np.float32)
        a = random.uniform(-self.degrees, self.degrees)
        s = random.uniform(1 - self.scale, 1 + self.scale)
        R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)

        # Shear
        S = np.eye(3, dtype=np.float32)
        S[0, 1] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)  # x shear (deg)
        S[1, 0] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)  # y shear (deg)

        # Translation
        T = np.eye(3, dtype=np.float32)
        T[0, 2] = (
            random.uniform(0.5 - self.translate, 0.5 + self.translate) * self.size[0]
        )  # x translation (pixels)
        T[1, 2] = (
            random.uniform(0.5 - self.translate, 0.5 + self.translate) * self.size[1]
        )  # y translation (pixels)

        # Combined rotation matrix
        M = T @ S @ R @ P @ C  # order of operations (right to left) is IMPORTANT
        # A single spatial transform for both three-channel modalities.
        # OpenCV Scalar has four entries: warping six channels together fills
        # the last three with (0, 114, 114), rather than the intended gray.
        if (border[0] != 0) or (border[1] != 0) or (M != np.eye(3)).any():

            def warp(part):
                part = np.ascontiguousarray(part)
                if self.perspective:
                    return cv2.warpPerspective(part, M, dsize=self.size, borderValue=(114, 114, 114))
                return cv2.warpAffine(part, M[:2], dsize=self.size, borderValue=(114, 114, 114))

            if img.ndim == 3 and img.shape[2] == 6:
                img = np.concatenate([warp(img[:, :, :3]), warp(img[:, :, 3:6])], axis=2)
            else:
                img = warp(img)
        return img, M, s


class PairedHSV(RandomHSV):
    def __call__(self, labels):
        img = labels["img"]
        if img.shape[2] == 3:
            if self.hgain or self.sgain or self.vgain:
                r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1  # random gains
                hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
                dtype = img.dtype  # uint8

                x = np.arange(0, 256, dtype=r.dtype)
                lut_hue = ((x * r[0]) % 180).astype(dtype)
                lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
                lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

                im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
                cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR, dst=img)  # no return needed
        else:
            im1 = img[:, :, :3]
            im2 = img[:, :, 3:]
            if self.hgain or self.sgain or self.vgain:
                r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1  # random gains
                hue1, sat1, val1 = cv2.split(cv2.cvtColor(im1, cv2.COLOR_BGR2HSV))
                dtype1 = im1.dtype  # uint8

                hue2, sat2, val2 = cv2.split(cv2.cvtColor(im2, cv2.COLOR_BGR2HSV))

                x = np.arange(0, 256, dtype=r.dtype)
                lut_hue = ((x * r[0]) % 180).astype(dtype1)
                lut_sat = np.clip(x * r[1], 0, 255).astype(dtype1)
                lut_val = np.clip(x * r[2], 0, 255).astype(dtype1)

                im_hsv1 = cv2.merge(
                    (cv2.LUT(hue1, lut_hue), cv2.LUT(sat1, lut_sat), cv2.LUT(val1, lut_val))
                )
                im1 = cv2.cvtColor(im_hsv1, cv2.COLOR_HSV2BGR)

                im_hsv2 = cv2.merge(
                    (cv2.LUT(hue2, lut_hue), cv2.LUT(sat2, lut_sat), cv2.LUT(val2, lut_val))
                )
                im2 = cv2.cvtColor(im_hsv2, cv2.COLOR_HSV2BGR)
                img = np.concatenate([im1, im2], axis=2)  # paired HSV result
        labels["img"] = img
        return labels


class PairedLetterBox(LetterBox):
    def __call__(self, labels=None, image=None):
        if labels is None:
            labels = {}
        img = labels.get("img") if image is None else image
        if img.shape[2] == 6:
            im1 = img[:, :, :3]
            im2 = img[:, :, 3:]
        shape = img.shape[:2]  # current shape [height, width]
        new_shape = labels.pop("rect_shape", self.new_shape)
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not self.scaleup:  # only scale down, do not scale up (for better val mAP)
            r = min(r, 1.0)

        # Compute padding
        ratio = r, r  # width, height ratios
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
        if self.auto:  # minimum rectangle
            dw, dh = np.mod(dw, self.stride), np.mod(dh, self.stride)  # wh padding
        elif self.scaleFill:  # stretch
            dw, dh = 0.0, 0.0
            new_unpad = (new_shape[1], new_shape[0])
            ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

        if self.center:
            dw /= 2  # divide padding into 2 sides
            dh /= 2

        if shape[::-1] != new_unpad:  # resize
            if img.shape[2] == 6:
                im1 = cv2.resize(im1, new_unpad, interpolation=cv2.INTER_LINEAR)
                im2 = cv2.resize(im2, new_unpad, interpolation=cv2.INTER_LINEAR)
            else:
                img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)) if self.center else 0, int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)) if self.center else 0, int(round(dw + 0.1))

        if img.shape[2] == 6:
            im1 = cv2.copyMakeBorder(
                im1, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )  # add border
            im2 = cv2.copyMakeBorder(
                im2, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )  # add border
            img = np.concatenate([im1, im2], axis=2)
        else:
            img = cv2.copyMakeBorder(
                img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )  # add border

        if labels.get("ratio_pad"):
            labels["ratio_pad"] = (labels["ratio_pad"], (left, top))  # for evaluation

        if len(labels):
            labels = self._update_labels(labels, ratio, dw, dh)
            labels["img"] = img
            labels["resized_shape"] = new_shape
            return labels
        else:
            return img


class PairedFormat(Format):
    def _format_img(self, img):
        if len(img.shape) < 3:
            img = np.expand_dims(img, -1)

        img = img.transpose(2, 0, 1)
        img1 = img[:3, :, :]
        img2 = img[3:, :, :]
        img1 = np.ascontiguousarray(img1[::-1] if random.uniform(0, 1) > self.bgr else img1)
        img2 = np.ascontiguousarray(img2[::-1] if random.uniform(0, 1) > self.bgr else img2)
        img = np.concatenate([img1, img2], axis=0)
        img = torch.from_numpy(img)

        return img
