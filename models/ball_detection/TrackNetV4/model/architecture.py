"""TrackNetV4 — faithful PyTorch port of the official TensorFlow model.

Layer-for-layer translation of third_party/TrackNetV4-main/src/models/TrackNetV4.py
and util.power_normalization / custom_loss. The official code is TensorFlow; this
port exists so the model runs and trains on the project's shared CPU PyTorch
environment. It is explicitly a PORT and is labelled as such in the model card.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn_relu(cin: int, cout: int, kernel: int = 3, bias: bool = True) -> nn.Sequential:
    # Keras order in TrackNetV4: Conv2D -> Activation('relu') -> BatchNormalization
    pad = kernel // 2
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=kernel, padding=pad, bias=bias),
        nn.ReLU(inplace=False),
        nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01),
    )


class MotionPromptLayer(nn.Module):
    """Grayscale frame difference + sigmoid power normalisation with trainable a, b."""

    def __init__(self, penalty_weight: float = 0.0):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.1))
        self.b = nn.Parameter(torch.tensor(0.0))
        self.lambda1 = float(penalty_weight)
        self.last_penalty: torch.Tensor | None = None
        self.register_buffer("_gray", torch.tensor([0.299, 0.587, 0.114]), persistent=False)

    def forward(self, video_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # video_seq: (B, 9, H, W) -> (B, T=3, C=3, H, W)
        b = video_seq.shape[0]
        x = video_seq.reshape(b, 3, 3, video_seq.shape[2], video_seq.shape[3])
        norm_seq = x * 0.225 + 0.45
        w = self._gray.to(norm_seq.dtype).view(1, 1, 3, 1, 1)
        gray = (norm_seq * w).sum(dim=2)  # (B, T, H, W)
        frame_diff = gray[:, 1:] - gray[:, :-1]  # (B, T-1, H, W)
        att = power_normalization(frame_diff, self.a, self.b)  # (B, 2, H, W)
        if self.training and self.lambda1 > 0:
            norm_att = att.unsqueeze(2)
            temp_diff = norm_att[:, 1:] - norm_att[:, :-1]
            penalty = self.lambda1 * torch.sum(torch.square(temp_diff)) / (gray.shape[2] * gray.shape[3] * (gray.shape[1] - 2) * b)
        else:
            penalty = torch.zeros((), device=video_seq.device)
        self.last_penalty = penalty
        return att, penalty


def power_normalization(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    scale = 5.0 / (0.45 * torch.abs(torch.tanh(a)) + 1e-1)
    return 1.0 / (1.0 + torch.exp(-scale * (torch.abs(x) - 0.6 * torch.tanh(b))))


class FusionLayerTypeA(nn.Module):
    def forward(self, f: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
        out1 = f[:, 0]
        out2 = f[:, 1] * att[:, 0]
        out3 = f[:, 2] * att[:, 1]
        return torch.stack([out1, out2, out3], dim=1)


class FusionLayerTypeB(nn.Module):
    def forward(self, f: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
        out1 = f[:, 0] * att[:, 0]
        out2 = f[:, 1] * ((att[:, 0] + att[:, 1]) / 2.0)
        out3 = f[:, 2] * att[:, 1]
        return torch.stack([out1, out2, out3], dim=1)


class TrackNetV4(nn.Module):
    def __init__(self, height: int = 288, width: int = 512, fusion_layer_type: str = "TypeA"):
        super().__init__()
        if fusion_layer_type not in ("TypeA", "TypeB"):
            raise ValueError("Unknown Motion Fusion Type")
        self.height, self.width, self.fusion_type = height, width, fusion_layer_type
        self.motion = MotionPromptLayer()
        self.fusion = FusionLayerTypeA() if fusion_layer_type == "TypeA" else FusionLayerTypeB()

        # Down path (official layers 1-13)
        self.d1 = _conv_bn_relu(9, 64)
        self.d2 = _conv_bn_relu(64, 64)
        self.d3 = _conv_bn_relu(64, 128)
        self.d4 = _conv_bn_relu(128, 128)
        self.d5 = _conv_bn_relu(128, 256)
        self.d6 = _conv_bn_relu(256, 256)
        self.d7 = _conv_bn_relu(256, 256)
        self.d8 = _conv_bn_relu(256, 512)
        self.d9 = _conv_bn_relu(512, 512)
        self.d10 = _conv_bn_relu(512, 512)
        # Up path (official layers 15-23)
        self.u1 = _conv_bn_relu(512 + 256, 256)
        self.u2 = _conv_bn_relu(256, 256)
        self.u3 = _conv_bn_relu(256, 256)
        self.u4 = _conv_bn_relu(256 + 128, 128)
        self.u5 = _conv_bn_relu(128, 128)
        self.u6 = _conv_bn_relu(128 + 64, 64)
        self.u7 = _conv_bn_relu(64, 64)
        self.head = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x: torch.Tensor, return_motion_penalty: bool = False):
        if x.shape[2] % 8 or x.shape[3] % 8:
            raise ValueError(f"TrackNetV4 needs H,W divisible by 8, got {tuple(x.shape[2:])}")
        att, penalty = self.motion(x)
        x1 = self.d2(self.d1(x))
        x = F.max_pool2d(x1, 2, 2)
        x2 = self.d4(self.d3(x))
        x = F.max_pool2d(x2, 2, 2)
        x3 = self.d7(self.d6(self.d5(x)))
        x = F.max_pool2d(x3, 2, 2)
        x = self.d10(self.d9(self.d8(x)))
        x = self.u3(self.u2(self.u1(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), x3], dim=1))))
        x = self.u5(self.u4(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), x2], dim=1)))
        x = self.u7(self.u6(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), x1], dim=1)))
        x = self.head(x)
        x = self.fusion(x, att)
        x = torch.sigmoid(x)
        if return_motion_penalty:
            return x, penalty
        return x


def tracknetv4_loss(y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Official squared-weighted BCE: -(1-p)^2*y*log(p) - p^2*(1-y)*log(1-p), summed over elements."""
    p = torch.clamp(y_pred, eps, 1.0 - eps)
    loss = -(torch.square(1 - p) * y_true * torch.log(p) + torch.square(p) * (1 - y_true) * torch.log(1 - p))
    return loss.sum()


def gen_target_disc(h: int, w: int, cx: float, cy: float, sigma: float = 2.5) -> torch.Tensor:
    """Binary disc radius sigma; zero map when cx/cy negative (official genHeatMap)."""
    if cx < 0 or cy < 0:
        return torch.zeros((h, w), dtype=torch.float32)
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    d2 = (yy - (cy + 1)) ** 2 + (xx - (cx + 1)) ** 2
    return (d2 <= sigma ** 2).float()
