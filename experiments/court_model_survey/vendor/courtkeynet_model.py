"""Vendored CourtKeyNet architecture (experiment-only).

Source: https://github.com/adithyanraj03/CourtKeyNet (MIT License)
Files combined: courtkeynet/models/{octave,polar,qcm,courtkeynet}.py
Upstream commit inspected: main branch, 2026-12.

We deliberately re-implement the standard SafeTensors reader in the harness
instead of importing the upstream ``utils/_safetensors.py``, which executes an
obfuscated base64+zlib blob. Running unknown obfuscated code is a supply-chain
risk and is unnecessary: SafeTensors has a simple, documented binary layout.

This file is a verbatim copy of the model classes with imports adjusted so the
whole architecture lives in one module (no relative imports).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Octave Feature Extractor
# ---------------------------------------------------------------------------
def _conv_bn_silu(c_in, c_out, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, s, p, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(inplace=True),
    )


class CourtSpecificShapeKernels(nn.Module):
    def __init__(self, c_in, c_out=64):
        super().__init__()
        self.h_conv = nn.Conv2d(c_in, c_out // 4, kernel_size=(1, 5),
                                padding=(0, 2), bias=False)
        self.v_conv = nn.Conv2d(c_in, c_out // 4, kernel_size=(5, 1),
                                padding=(2, 0), bias=False)
        self.corner = nn.Conv2d(c_in, c_out // 2, kernel_size=3,
                                padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        out = torch.cat([self.h_conv(x), self.v_conv(x), self.corner(x)], dim=1)
        return self.act(self.bn(out))


class FractalResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = _conv_bn_silu(c, c, 3, 1, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.conv2(self.conv1(x)))


class FourierFeatureEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.filter_re = nn.Parameter(torch.randn(1, c, 1, 1) * 0.02)
        self.filter_im = nn.Parameter(torch.randn(1, c, 1, 1) * 0.02)
        self.proj = nn.Conv2d(c * 2, c, 1)

    def forward(self, x):
        x_f32 = x.float()
        X = torch.fft.rfft2(x_f32, norm="ortho")
        filt = torch.complex(self.filter_re, self.filter_im)
        x_freq = torch.fft.irfft2(X * filt, s=x.shape[-2:], norm="ortho")
        return self.proj(torch.cat([x, x_freq.to(x.dtype)], dim=1))


class NonLocalSelfSimilarity(nn.Module):
    def __init__(self, c, reduction=2, spatial_reduction=8):
        super().__init__()
        c_red = max(c // reduction, 32)
        self.spatial_reduction = spatial_reduction
        self.q = nn.Conv2d(c, c_red, 1)
        self.k = nn.Conv2d(c, c_red, 1)
        self.v = nn.Conv2d(c, c, 1)
        self.out = nn.Conv2d(c, c, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        x_down = F.avg_pool2d(x, self.spatial_reduction) if self.spatial_reduction > 1 else x
        _, _, H_d, W_d = x_down.shape
        q = self.q(x_down).flatten(2).transpose(1, 2)
        k = self.k(x_down).flatten(2)
        v = self.v(x_down).flatten(2).transpose(1, 2)
        attn = torch.softmax(q @ k / (q.shape[-1] ** 0.5), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, C, H_d, W_d)
        if self.spatial_reduction > 1:
            out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
        return x + self.gamma * self.out(out)


class CourtFeatureAggregator(nn.Module):
    def __init__(self, c, num_orientations=8):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(c, c, 3, padding=i + 1, dilation=i + 1, groups=c, bias=False)
            for i in range(num_orientations)
        ])
        self.fuse = nn.Conv2d(c * num_orientations, c, 1)

    def forward(self, x):
        return self.fuse(torch.cat([conv(x) for conv in self.convs], dim=1))


class OctaveFeatureExtractor(nn.Module):
    def __init__(self, c_band=64):
        super().__init__()
        self.stem = nn.Sequential(
            _conv_bn_silu(3, c_band, 3, 2, 1),
            _conv_bn_silu(c_band, c_band, 3, 1, 1),
        )
        self.high_path = nn.Sequential(
            CourtSpecificShapeKernels(c_band, c_band),
            FractalResidualBlock(c_band),
        )
        self.mid_path = nn.Sequential(
            CourtSpecificShapeKernels(c_band, c_band),
            FractalResidualBlock(c_band),
            NonLocalSelfSimilarity(c_band),
        )
        self.low_path = nn.Sequential(
            CourtFeatureAggregator(c_band),
            FourierFeatureEncoder(c_band),
        )
        self.fuse = nn.Conv2d(c_band * 3, c_band * 2, 1)

    def forward(self, x):
        x = self.stem(x)
        f_high = x
        f_mid = F.avg_pool2d(x, 2)
        f_low = F.avg_pool2d(x, 4)
        f_high = self.high_path(f_high)
        f_mid = self.mid_path(f_mid)
        f_low = self.low_path(f_low)
        f_mid = F.interpolate(f_mid, size=f_high.shape[-2:], mode="bilinear", align_corners=False)
        f_low = F.interpolate(f_low, size=f_high.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f_high, f_mid, f_low], dim=1))


# ---------------------------------------------------------------------------
# Polar Transform Attention
# ---------------------------------------------------------------------------
class PolarTransformAttention(nn.Module):
    def __init__(self, c, r_bins=64, theta_bins=128):
        super().__init__()
        self.r_bins = r_bins
        self.theta_bins = theta_bins
        self.polar_conv = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.attn_head = nn.Sequential(
            nn.Conv2d(c, c // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c // 4, 1, 1),
            nn.Sigmoid(),
        )

    def cartesian_to_polar_grid(self, H, W, device):
        theta = torch.linspace(0, 2 * math.pi, self.theta_bins, device=device)
        r = torch.linspace(0, 1, self.r_bins, device=device)
        R, THETA = torch.meshgrid(r, theta, indexing="ij")
        X = R * torch.cos(THETA)
        Y = R * torch.sin(THETA)
        return torch.stack([X, Y], dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        grid = self.cartesian_to_polar_grid(H, W, x.device).unsqueeze(0).expand(B, -1, -1, -1)
        x_polar = F.grid_sample(x, grid, align_corners=False)
        x_polar = self.polar_conv(x_polar)
        x_polar = F.interpolate(x_polar, size=(H, W), mode="bilinear", align_corners=False)
        return x * self.attn_head(x_polar)


# ---------------------------------------------------------------------------
# Quadrilateral Constraint Module
# ---------------------------------------------------------------------------
class QuadrilateralConstraintModule(nn.Module):
    def __init__(self, feature_dim, hidden_dims=(64, 128)):
        super().__init__()
        dims = [10] + list(hidden_dims) + [feature_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.extend([nn.Linear(dims[i], dims[i + 1]), nn.ReLU(inplace=True)])
        self.mlp = nn.Sequential(*layers[:-1])

    def compute_geometric_features(self, kpts):
        edges = []
        for i in range(4):
            edges.append(torch.norm(kpts[:, i] - kpts[:, (i + 1) % 4], dim=1, keepdim=True))
        edges = torch.cat(edges, dim=1)
        d13 = torch.norm(kpts[:, 0] - kpts[:, 2], dim=1, keepdim=True)
        d24 = torch.norm(kpts[:, 1] - kpts[:, 3], dim=1, keepdim=True)
        angles = []
        for i in range(4):
            prev, curr, nxt = kpts[:, (i - 1) % 4], kpts[:, i], kpts[:, (i + 1) % 4]
            v1, v2 = prev - curr, nxt - curr
            cos = (v1 * v2).sum(dim=1) / (torch.norm(v1, dim=1) * torch.norm(v2, dim=1) + 1e-8)
            angles.append(torch.acos(torch.clamp(cos, -1, 1)).unsqueeze(1))
        return torch.cat([edges, d13, d24, *angles], dim=1)

    def forward(self, kpt_features, kpts_init):
        geom = self.compute_geometric_features(kpts_init)
        return kpt_features + self.mlp(geom).unsqueeze(1)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class CourtKeyNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        c_band = config["model"]["ofe"]["channels_per_band"]
        c_feat = config["model"]["feature_dim"]
        num_kpt = config["model"]["num_keypoints"]

        self.backbone = OctaveFeatureExtractor(c_band=c_band)
        self.pta = PolarTransformAttention(
            c=c_band * 2,
            r_bins=config["model"]["pta"]["radial_bins"],
            theta_bins=config["model"]["pta"]["angular_bins"],
        )
        self.neck = nn.Sequential(
            nn.Conv2d(c_band * 2, c_feat, 1, bias=False),
            nn.BatchNorm2d(c_feat),
            nn.SiLU(inplace=True),
        )
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(c_feat, c_feat, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c_feat),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_feat, num_kpt, 1),
        )
        self.kpt_proj = nn.Linear(c_feat, c_feat)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=c_feat,
            nhead=config["model"]["transformer"]["num_heads"],
            dim_feedforward=config["model"]["transformer"]["dim_feedforward"],
            dropout=config["model"]["transformer"]["dropout"],
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config["model"]["transformer"]["num_layers"],
        )
        self.qcm = QuadrilateralConstraintModule(
            feature_dim=c_feat,
            hidden_dims=config["model"]["qcm"]["hidden_dims"],
        )
        self.offset_head = nn.Sequential(
            nn.Linear(c_feat, c_feat // 2),
            nn.ReLU(inplace=True),
            nn.Linear(c_feat // 2, 2),
            nn.Tanh(),
        )
        self.max_offset = 0.1

    def soft_argmax_2d(self, heatmaps):
        B, K, H, W = heatmaps.shape
        probs = F.softmax(heatmaps.view(B, K, -1), dim=-1)
        y = torch.linspace(0, 1, H, device=heatmaps.device)
        x = torch.linspace(0, 1, W, device=heatmaps.device)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).view(-1, 2)
        return torch.matmul(probs, grid)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.pta(feat)
        feat = self.neck(feat)
        heatmaps = self.heatmap_head(feat)
        kpts_init = self.soft_argmax_2d(heatmaps)
        grid = kpts_init.view(x.size(0), 4, 1, 2) * 2 - 1
        kpt_feats = F.grid_sample(feat, grid, align_corners=False).squeeze(-1).permute(0, 2, 1)
        kpt_feats = self.transformer(self.kpt_proj(kpt_feats))
        kpt_feats = self.qcm(kpt_feats, kpts_init)
        offsets = self.offset_head(kpt_feats) * self.max_offset
        kpts_refined = torch.clamp(kpts_init + offsets, 0, 1)
        return {
            "heatmaps": heatmaps,
            "kpts_init": kpts_init,
            "kpts_refined": kpts_refined,
            "offsets": offsets,
        }
