# Ultralytics YOLO, AGPL-3.0. Adapted from M4-SAR / E2E-OSDet.
import numpy as np
import torch
import torch.nn.functional as F
from timm.layers import DropPath
from torch import nn
from torch.nn.functional import scaled_dot_product_attention as sdpa
from ultralytics.nn.modules import Conv

from .pmha import SpatialGeometryBranch

try:
    from flash_attn import flash_attn_func

    USE_FLASH_ATTN = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
except ImportError:
    USE_FLASH_ATTN = False


class Grad_edge(nn.Module):
    def __init__(
        self,
        kensize=5,
    ):
        super(Grad_edge, self).__init__()
        self.k = kensize

        def creat_gauss_kernel(r=1):
            M_13 = np.concatenate([np.ones([r + 1, 2 * r + 1]), np.zeros([r, 2 * r + 1])], axis=0)
            M_23 = np.concatenate([np.zeros([r, 2 * r + 1]), np.ones([r + 1, 2 * r + 1])], axis=0)

            M_11 = np.concatenate([np.ones([2 * r + 1, r + 1]), np.zeros([2 * r + 1, r])], axis=1)
            M_21 = np.concatenate([np.zeros([2 * r + 1, r]), np.ones([2 * r + 1, r + 1])], axis=1)
            return (
                torch.from_numpy((M_13)).float(),
                torch.from_numpy((M_23)).float(),
                torch.from_numpy((M_11)).float(),
                torch.from_numpy((M_21)).float(),
            )

        M13, M23, M11, M21 = creat_gauss_kernel(self.k)
        weight_x1 = M11.view(1, 1, self.k * 2 + 1, self.k * 2 + 1)
        weight_x2 = M21.view(1, 1, self.k * 2 + 1, self.k * 2 + 1)
        weight_y1 = M13.view(1, 1, self.k * 2 + 1, self.k * 2 + 1)
        weight_y2 = M23.view(1, 1, self.k * 2 + 1, self.k * 2 + 1)
        self.register_buffer("weight_x1", weight_x1)
        self.register_buffer("weight_x2", weight_x2)
        self.register_buffer("weight_y1", weight_y1)
        self.register_buffer("weight_y2", weight_y2)

    @torch.no_grad()
    def forward(self, x):
        # input is RGB image with shape [B 3 H W]
        x = F.pad(x, pad=(self.k, self.k, self.k, self.k), mode="reflect") + 1e-2
        gx_1 = F.conv2d(x, self.weight_x1, bias=None, stride=1, padding=0, groups=1)
        gx_2 = F.conv2d(x, self.weight_x2, bias=None, stride=1, padding=0, groups=1)
        gy_1 = F.conv2d(x, self.weight_y1, bias=None, stride=1, padding=0, groups=1)
        gy_2 = F.conv2d(x, self.weight_y2, bias=None, stride=1, padding=0, groups=1)
        gx_rgb = torch.log((gx_1) / (gx_2))
        gy_rgb = torch.log((gy_1) / (gy_2))
        # norm_rgb = torch.cat([gx_rgb,gy_rgb],dim=1)
        norm_rgb = torch.stack([gx_rgb, gy_rgb], dim=-1).norm(dim=-1)
        return norm_rgb.nan_to_num().type(torch.uint8).type(x.dtype)


class FAM_OPT(nn.Module):  # Filter Augment Module (FAM)
    """FAM"""

    def __init__(self):
        """Initializes the FAM module."""
        super(FAM_OPT, self).__init__()
        self.grad = Grad_edge()

    def forward(self, x):
        """Forward pass through FAM layer."""
        filter0 = self.grad(x[:, 0, :, :].unsqueeze(1))
        filter1 = self.grad(x[:, 1, :, :].unsqueeze(1))
        filter2 = self.grad(x[:, 2, :, :].unsqueeze(1))
        y = torch.cat((filter0, filter1, filter2), axis=1)  # M4-SAR
        out = x[:, :3, :, :] + 0.1 * y
        return out


class FAM_SAR(nn.Module):  # Filter Augment Module (FAM)
    """FAM"""

    def __init__(self):
        """Initializes the FAM module."""
        super(FAM_SAR, self).__init__()
        self.grad = Grad_edge()

    def forward(self, x):
        """Forward pass through FAM layer."""
        filter = self.grad(x[:, 5, :, :].unsqueeze(1))
        y = torch.cat((filter, filter, filter), axis=1)  # M4-SAR
        out = x[:, 3:, :, :] + 0.1 * y
        return out


class Add_GPT(nn.Module):
    #  x + transformer[0] or x + transformer[1]
    def __init__(self, c1, index):
        super().__init__()
        self.index = index

    def forward(self, x):
        if self.index == 0:
            return torch.add(x[0], x[1][0])
        elif self.index == 1:
            return torch.add(x[0], x[1][1])


class A_Attn(nn.Module):
    """Area attention over paired features, with an optional FlashAttention backend."""

    def __init__(self, dim, num_heads, area=1):
        """Initializes the area-attention module, a simple yet efficient attention module for YOLO."""
        super().__init__()
        self.area = area

        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.qkv1 = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 7, 1, 3, g=dim, act=False)

    def forward(self, x, x1):
        """Processes the input tensor 'x' through the area-attention"""
        B1, C1, H1, W1 = x.shape
        if H1 % self.area != 0:
            pad1 = self.area - (H1 % self.area)
            x = F.pad(x, pad=(0, pad1, 0, pad1))
            x1 = F.pad(x1, pad=(0, pad1, 0, pad1))
            B, C, H, W = x.shape
            N = H * W
        else:
            B, C, H, W = x.shape
            N = H * W
        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        qkv1 = self.qkv1(x1).flatten(2).transpose(1, 2)

        qkv = qkv + qkv1

        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, C * 3)
            B, N, _ = qkv.shape
        q, k, v = qkv.view(B, N, self.num_heads, self.head_dim * 3).split(
            [self.head_dim, self.head_dim, self.head_dim], dim=3
        )

        if x.is_cuda and USE_FLASH_ATTN:
            x = flash_attn_func(q.contiguous().half(), k.contiguous().half(), v.contiguous().half()).to(
                q.dtype
            )
        elif x.is_cuda and not USE_FLASH_ATTN:
            x = sdpa(
                q.permute(0, 2, 1, 3),
                k.permute(0, 2, 1, 3),
                v.permute(0, 2, 1, 3),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
            )
            x = x.permute(0, 2, 1, 3)
        else:
            q = q.permute(0, 2, 3, 1)
            k = k.permute(0, 2, 3, 1)
            v = v.permute(0, 2, 3, 1)
            attn = (q.transpose(-2, -1) @ k) * (self.head_dim**-0.5)
            max_attn = attn.max(dim=-1, keepdim=True).values
            exp_attn = torch.exp(attn - max_attn)
            attn = exp_attn / exp_attn.sum(dim=-1, keepdim=True)
            x = v @ attn.transpose(-2, -1)
            x = x.permute(0, 3, 1, 2)
            v = v.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            v = v.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape

        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2)

        x = x + self.pe(v)
        x = self.proj(x)

        x = x[:, :, :H1, :W1]
        return x


class MLLABlock(nn.Module):
    r"""MLLA Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(
        self,
        dim,
        mlp_ratio=2.0,
        qkv_bias=True,
        drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        **kwargs,
    ):
        super().__init__()
        num_heads = int(dim / 32)
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio

        self.cpe1 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.cpe1_1 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.norm1_1 = norm_layer(dim)
        self.in_proj = nn.Linear(dim, dim)
        self.in_proj_1 = nn.Linear(dim, dim)
        self.act_proj = nn.Linear(dim, dim)
        self.act_proj_1 = nn.Linear(dim, dim)
        self.dwc = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.dwc_1 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.act = nn.SiLU()
        self.act_1 = nn.SiLU()
        self.attn = A_Attn(dim, num_heads=num_heads, area=2)  # Area Attention
        self.out_proj = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.cpe2 = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = norm_layer(dim)

    def forward(self, rgb, sar):
        x = rgb
        x1 = sar
        B, C, H, W = x.shape
        x = x.flatten(2).permute(0, 2, 1)
        x1 = x1.flatten(2).permute(0, 2, 1)
        B, L, C = x.shape

        x = x + self.cpe1(x.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        x1 = x1 + self.cpe1_1(x1.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        shortcut = x

        x = self.norm1(x)
        x1 = self.norm1_1(x1)
        act_res = self.act(self.act_proj(x))
        x = self.in_proj(x).view(B, H, W, C)
        x1 = self.in_proj_1(x1).view(B, H, W, C)
        x = self.act(self.dwc(x.permute(0, 3, 1, 2)))
        x1 = self.act_1(self.dwc_1(x1.permute(0, 3, 1, 2)))

        # Area Attention
        x = self.attn(x, x1).permute(0, 2, 3, 1).contiguous().view(B, L, C)

        x = self.out_proj(x * act_res)
        x = shortcut + self.drop_path(x)
        x = x + self.cpe2(x.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)

        # FFN
        # x = x + self.drop_path(self.mlp(self.norm2(x)))
        x = x.view(B, H, W, C)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x


class AFM(nn.Module):  # Area-attention Fusion Module (AFM)
    """Concatenate a list of tensors along dimension."""

    def __init__(self, c1):
        super(AFM, self).__init__()
        self.mlla = MLLABlock(dim=c1)

    def forward(self, x):
        fuse = self.mlla(x[0], x[1])
        return fuse


class SpatialGeometryAFM(AFM):
    """Post-AFM P3/P4/P5 residual, with unaligned content64/spatial8/phase8."""

    def __init__(self, c1, level):
        super().__init__(c1)

        self.phase = SpatialGeometryBranch(c1, level)
        self.placement = "post"

    def forward(self, x):
        if not isinstance(x, (list, tuple)) or len(x) != 2 or x[0].shape != x[1].shape:
            raise ValueError("Expected paired same-shape optical/SAR tensors")
        base = self.mlla(x[0], x[1])
        correction = self.phase.correction(x[0], x[1])
        result = base + correction
        return result
