"""
CNN-Transformer Hybrid Model for Age, Gender & Health Marker Prediction.

Architecture:
  - EfficientNet-B3 CNN backbone for local feature extraction
  - Transformer encoder for global facial feature relationships
  - Three task heads: age regression, gender classification, health markers
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights


class PatchEmbedding(nn.Module):
    """Projects CNN feature map into patch tokens for the Transformer."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 1):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H', W')
        B, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H'*W', embed_dim)
        return self.norm(x)


class TransformerEncoderBlock(nn.Module):
    """Single Transformer encoder block with multi-head self-attention."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        # Self-attention with residual
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, normed, normed)
        x = x + attn_out
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class HealthMarkerHead(nn.Module):
    """
    Predicts health indicators: fatigue, skin_condition, stress.
    Outputs a 3-dim sigmoid vector (continuous scores 0-1).
    """

    def __init__(self, in_features: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 3),  # fatigue, skin_condition, stress
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class CNNTransformerModel(nn.Module):
    """
    Hybrid CNN-Transformer model for multi-task facial analysis.

    Inputs:  RGB image tensor (B, 3, 224, 224)
    Outputs:
      - age_pred   : (B,)       float  – predicted age
      - gender_logits: (B, 2)   float  – [female_logit, male_logit]
      - health_scores:(B, 3)    float  – [fatigue, skin, stress] in [0,1]
    """

    HEALTH_LABELS = ["fatigue", "skin_condition", "stress"]

    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_transformer_layers: int = 4,
        dropout: float = 0.1,
        pretrained: bool = True,
    ):
        super().__init__()

        weights = EfficientNet_B3_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b3(weights=weights)
        # Remove the classifier; keep up to the last conv block
        self.cnn_features = backbone.features  # output: (B, 1536, 7, 7) for 224×224
        self.cnn_out_channels = 1536

        self.patch_embed = PatchEmbedding(self.cnn_out_channels, embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 50, embed_dim))  # 7*7+1 = 50
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.transformer_blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(embed_dim, num_heads, dropout=dropout)
                for _ in range(num_transformer_layers)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        self.age_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )
        self.gender_head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )
        self.health_head = HealthMarkerHead(embed_dim)

        self.attention_maps = []

    def forward(self, x: torch.Tensor):
        self.attention_maps = []

        # 1. CNN feature extraction
        cnn_out = self.cnn_features(x)  # (B, 1536, 7, 7)

        # 2. Patch embedding
        tokens = self.patch_embed(cnn_out)  # (B, 49, embed_dim)

        # 3. Prepend CLS token
        B = tokens.size(0)
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        tokens = torch.cat([cls, tokens], dim=1)  # (B, 50, embed_dim)
        tokens = tokens + self.pos_embed[:, : tokens.size(1)]

        # 4. Transformer encoding
        for block in self.transformer_blocks:
            tokens, attn_w = block(tokens)
            self.attention_maps.append(attn_w.detach())

        tokens = self.norm(tokens)
        cls_out = tokens[:, 0]  # (B, embed_dim)

        # 5. Task heads
        age_pred = self.age_head(cls_out).squeeze(-1)  # (B,)
        gender_logits = self.gender_head(cls_out)  # (B, 2)
        health_scores = self.health_head(cls_out)  # (B, 3)

        return age_pred, gender_logits, health_scores

    def get_attention_rollout(self) -> torch.Tensor:
        """
        Compute attention rollout across all transformer layers.
        Returns attention map of shape (B, num_patches+1, num_patches+1).
        """
        if not self.attention_maps:
            raise RuntimeError("Run a forward pass first.")

        rollout = None
        for attn in self.attention_maps:
            attn_avg = attn  # (B, N, N)
            residual_connection = torch.eye(attn_avg.size(-1), device=attn_avg.device).unsqueeze(0)
            attn_avg = 0.5 * attn_avg + 0.5 * residual_connection  # residual connection
            # Normalise rows
            attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)
            rollout = attn_avg if rollout is None else torch.bmm(attn_avg, rollout)

        return rollout  # (B, N, N)


def build_model(pretrained: bool = True, **kwargs) -> CNNTransformerModel:
    """Factory function: returns model on available device."""
    model = CNNTransformerModel(pretrained=pretrained, **kwargs)
    return model


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    dummy = torch.randn(2, 3, 224, 224).to(device)
    age, gender, health = model(dummy)
    print(f"Age shape:    {age.shape}")
    print(f"Gender shape: {gender.shape}")
    print(f"Health shape: {health.shape}")
    rollout = model.get_attention_rollout()
    print(f"Rollout shape:{rollout.shape}")
