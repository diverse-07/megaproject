"""SignBridgeNet: Custom Temporal Conv + BiGRU + Self-Attention model for MediaPipe Holistic signs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ml.features import FEATURE_DIM


class TemporalConvBlock(nn.Module):
    """Residual 1D temporal convolution block with LayerNorm and GELU."""

    def __init__(self, channels: int, kernel_size: int, dropout: float = 0.2) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        residual = x
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        y = self.norm(y)
        y = F.gelu(y)
        y = self.drop(y)
        return residual + y


class AttentionPooling(nn.Module):
    """Learnable attention pooling over variable-salience signing frames."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.scorer(x), dim=1)
        return torch.sum(x * weights, dim=1)


class SignBridgeNet(nn.Module):
    """Lightweight spatiotemporal neural network tailored for browser ONNX Runtime Web.

    Computes first-order motion velocity deltas internally from camera-invariant Holistic features,
    processes local articulation via multi-scale temporal convolutions, models stroke order with
    BiGRU + Multi-Head Self-Attention, and emits class logits plus an L2-normalized embedding.
    """

    def __init__(
        self,
        num_classes: int,
        feature_dim: int = FEATURE_DIM,
        model_dim: int = 192,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.stem = nn.Sequential(
            nn.Linear(feature_dim * 2, model_dim),
            nn.LayerNorm(model_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
        )
        self.tconv_short = TemporalConvBlock(model_dim, kernel_size=3, dropout=dropout)
        self.tconv_wide = TemporalConvBlock(model_dim, kernel_size=5, dropout=dropout)

        self.gru = nn.GRU(
            input_size=model_dim,
            hidden_size=model_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=4,
            dim_feedforward=model_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.attn_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.pool = AttentionPooling(model_dim)
        self.head_norm = nn.LayerNorm(model_dim * 2)
        self.embed_proj = nn.Sequential(
            nn.Linear(model_dim * 2, 192),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # features: (B, T, FEATURE_DIM)
        zeros_first = torch.zeros_like(features[:, :1, :])
        velocity = torch.cat([zeros_first, features[:, 1:, :] - features[:, :-1, :]], dim=1)
        x = torch.cat([features, velocity], dim=-1)

        x = self.stem(x)
        x = self.tconv_short(x)
        x = self.tconv_wide(x)

        gru_out, _ = self.gru(x)
        attn_out = self.attn_encoder(gru_out + x)

        attn_pooled = self.pool(attn_out)
        max_pooled = torch.max(attn_out, dim=1).values
        fused = self.head_norm(torch.cat([attn_pooled, max_pooled], dim=-1))

        embedding = F.normalize(self.embed_proj(fused), p=2, dim=-1)
        logits = self.classifier(embedding)
        return logits, embedding
