"""EfficientNet-B3 classifiers for the health markers (timm backbone)."""
import timm
import torch
import torch.nn as nn


class EffNetB3Classifier(nn.Module):
    """Plain EfficientNet-B3: global pooled features -> dropout -> linear."""

    def __init__(self, num_classes, pretrained=True, drop=0.3, drop_path=0.0):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = timm.create_model("efficientnet_b3", pretrained=pretrained,
                                          num_classes=0, global_pool="avg", drop_path_rate=drop_path)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(self.backbone.num_features, num_classes))

    def forward(self, x):
        return self.head(self.backbone(x))

    def head_parameters(self):
        return self.head.parameters()

    def set_backbone_trainable(self, flag):
        for p in self.backbone.parameters():
            p.requires_grad = flag

    def gradcam_layer(self):
        return self.backbone.conv_head


class EffNetB3ViT(nn.Module):
    """EfficientNet-B3 feature grid -> 512-d tokens + CLS -> 4-layer, 8-head Transformer -> head.
    Mirrors the existing age/gender model so both can share code in the app."""

    def __init__(self, num_classes, pretrained=True, dim=512, depth=4, heads=8, drop=0.2, img_size=300,
                 drop_path=0.0):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = timm.create_model("efficientnet_b3", pretrained=pretrained,
                                          num_classes=0, global_pool="", drop_path_rate=drop_path)
        c = self.backbone.num_features
        with torch.no_grad():
            n_tok = self.backbone(torch.zeros(1, 3, img_size, img_size)).shape[-2:].numel()
        self.proj = nn.Conv2d(c, dim, 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, drop, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(dim, num_classes))

    def forward(self, x):
        f = self.proj(self.backbone(x)).flatten(2).transpose(1, 2)  # B, N, dim
        t = torch.cat([self.cls.expand(len(f), -1, -1), f], 1)
        if t.shape[1] != self.pos.shape[1]:  # different input size at inference
            raise ValueError(f"expected {self.pos.shape[1]-1} tokens, got {t.shape[1]-1}; "
                             "use the img_size stored in the checkpoint")
        t = self.encoder(t + self.pos)
        return self.head(self.norm(t[:, 0]))

    def head_parameters(self):
        for m in (self.proj, self.encoder, self.norm, self.head):
            yield from m.parameters()
        yield self.cls
        yield self.pos

    def set_backbone_trainable(self, flag):
        for p in self.backbone.parameters():
            p.requires_grad = flag

    def gradcam_layer(self):
        return self.backbone.conv_head


def build_model(arch, num_classes, pretrained=True, img_size=300, drop=None, drop_path=0.0):
    if arch == "effnet_b3":
        return EffNetB3Classifier(num_classes, pretrained, drop=0.3 if drop is None else drop,
                                  drop_path=drop_path)
    if arch == "effnet_b3_vit":
        return EffNetB3ViT(num_classes, pretrained, img_size=img_size, drop=0.2 if drop is None else drop,
                           drop_path=drop_path)
    raise ValueError(arch)
