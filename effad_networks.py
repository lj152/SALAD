#!/usr/bin/python
# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_autoencoder(in_channels=3, out_channels=384):
    return nn.Sequential(
        # encoder
        nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=4, stride=2,
                  padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=2,
                  padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2,
                  padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2,
                  padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=2,
                  padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=8),
        # decoder
        nn.Upsample(size=3, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1,
                  padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Upsample(size=8, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1,
                  padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Upsample(size=15, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1,
                  padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Upsample(size=32, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1,
                  padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Upsample(size=63, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1,
                  padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Upsample(size=127, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=4, stride=1,
                  padding=2),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Upsample(size=56, mode='bilinear'),
        nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1,
                  padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=64, out_channels=out_channels, kernel_size=3,
                  stride=1, padding=1)
    )

def get_pdn_small(in_channels=3, out_channels=384, padding=False):
    pad_mult = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channels, out_channels=128, kernel_size=4,
                  padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4,
                  padding=3 * pad_mult),
        nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3,
                  padding=1 * pad_mult),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels=256, out_channels=out_channels, kernel_size=4)
    )

def get_pdn_medium(in_channels=3, out_channels=384, padding=False):
    pad_mult = 1 if padding else 0
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channels, out_channels=256, kernel_size=4,
                  padding=3 * pad_mult),
        nn.ReLU(),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4,
                  padding=3 * pad_mult),
        nn.ReLU(),
        nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3,
                  padding=1 * pad_mult),
        nn.ReLU(),
        nn.Conv2d(in_channels=512, out_channels=out_channels, kernel_size=4),
        nn.ReLU(),
        nn.Conv2d(in_channels=out_channels, out_channels=out_channels,
                  kernel_size=1)
    )


class CrossModalFusionAdapter(nn.Module):
    """Lightweight dynamic-gated cross-attention adapter.

    Fuses appearance features from the EfficientAD student network with
    semantic features from the composition U-Net encoder.  Query (Q) is
    projected from appearance features; Key (K) and Value (V) are projected
    from semantic features.  A learned scalar gate per sample controls how
    much of the cross-attention output is blended into the residual stream,
    suppressing unnecessary fusion in background or information-poor regions.

    Complexity: O(n^2 * d_k) where n = (H / downsample_factor)^2.
    With the default downsample_factor=2 and H=56: n = 28*28 = 784.

    Args:
        app_dim: Channel depth of appearance feature map (student output).
        sem_dim: Channel depth of semantic feature map (U-Net encoder output).
        d_k: Projection dimension for Q and K.
        d_v: Projection dimension for V.
        downsample_factor: Stride-factor applied to appearance features before
            attention to reduce the quadratic token cost.
    """

    def __init__(
        self,
        app_dim: int = 384,
        sem_dim: int = 512,
        d_k: int = 64,
        d_v: int = 64,
        downsample_factor: int = 2,
    ):
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.scale = math.sqrt(d_k)
        self.downsample_factor = downsample_factor

        self.W_Q = nn.Linear(app_dim, d_k, bias=False)
        self.W_K = nn.Linear(sem_dim, d_k, bias=False)
        self.W_V = nn.Linear(sem_dim, d_v, bias=False)
        self.W_out = nn.Linear(d_v, app_dim, bias=False)
        # Gate: maps global Q-mean and K-mean to a [B, 1, 1] scalar in (0,1).
        # Bias initialised to -4 so sigmoid(-4) ≈ 0.018: the gate starts nearly
        # closed, letting W_Q/K/V/out stabilise before cross-branch fusion begins.
        # As training progresses, W_gate learns to open the gate when both
        # appearance and semantic signals are simultaneously anomalous.
        self.W_gate = nn.Linear(d_k + d_k, 1)
        nn.init.xavier_uniform_(self.W_gate.weight)
        nn.init.constant_(self.W_gate.bias, -2.0)

        self.norm_app = nn.LayerNorm(app_dim)
        self.norm_sem = nn.LayerNorm(sem_dim)

    def forward(
        self, app_feat: torch.Tensor, sem_feat: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            app_feat: Appearance feature map  [B, app_dim, H, W].
            sem_feat: Semantic feature map     [B, sem_dim, H', W'].

        Returns:
            Fused feature map of shape [B, app_dim, H, W].
        """
        B, C_app, H, W = app_feat.shape

        # Optionally pool appearance features to reduce attention token count
        if self.downsample_factor > 1:
            H_d = H // self.downsample_factor
            W_d = W // self.downsample_factor
            app_down = F.avg_pool2d(app_feat, self.downsample_factor)
        else:
            H_d, W_d = H, W
            app_down = app_feat

        # Align semantic features to the (possibly downsampled) spatial size
        sem_aligned = F.interpolate(
            sem_feat, size=(H_d, W_d), mode='bilinear', align_corners=False
        )

        # Flatten spatial dims → sequence format [B, n, C]
        app_seq = app_down.flatten(2).permute(0, 2, 1)    # [B, n, C_app]
        sem_seq = sem_aligned.flatten(2).permute(0, 2, 1)  # [B, n, C_sem]

        app_seq_norm = self.norm_app(app_seq)
        sem_seq_norm = self.norm_sem(sem_seq)

        Q = self.W_Q(app_seq_norm)  # [B, n, d_k]
        K = self.W_K(sem_seq_norm)  # [B, n, d_k]
        V = self.W_V(sem_seq_norm)  # [B, n, d_v]

        # Dynamic gate: global context decides per-sample fusion strength
        gate = torch.sigmoid(
            self.W_gate(torch.cat([Q.mean(dim=1), K.mean(dim=1)], dim=-1))
        )  # [B, 1]
        gate = gate.unsqueeze(1)  # [B, 1, 1]

        # Scaled dot-product cross-attention (Q from appearance, K/V from semantics)
        attn = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # [B, n, n]
        attn = F.softmax(attn, dim=-1)
        attn_out = self.W_out(torch.bmm(attn, V))  # [B, n, C_app]

        # Gated residual: blend cross-attention output with identity path.
        # (1-gate)*app_seq already encodes the identity/skip path, so no
        # additional residual is added after upsampling.
        fused_seq = gate * attn_out + (1.0 - gate) * app_seq  # [B, n, C_app]

        fused_down = fused_seq.permute(0, 2, 1).view(B, C_app, H_d, W_d)

        # Upsample back to original appearance resolution
        if self.downsample_factor > 1:
            fused = F.interpolate(
                fused_down, size=(H, W), mode='bilinear', align_corners=False
            )
        else:
            fused = fused_down

        return fused
