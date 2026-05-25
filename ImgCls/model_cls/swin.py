import torch
import torch.nn as nn
from torchvision.models import (
    swin_t, Swin_T_Weights,
    swin_s, Swin_S_Weights,
    swin_b, Swin_B_Weights,
)


def _build_swin_tv(size: str = 'S', num_classes: int = 1000, pretrained: bool = True) -> nn.Module:
    size = size.upper()
    if size == 'T':
        core = swin_t(weights=Swin_T_Weights.DEFAULT if pretrained else None)
    elif size == 'S':
        core = swin_s(weights=Swin_S_Weights.DEFAULT if pretrained else None)
    elif size == 'B':
        core = swin_b(weights=Swin_B_Weights.DEFAULT if pretrained else None)
    else:
        raise ValueError

    if getattr(core.head, 'out_features', num_classes) != num_classes:
        core.head = nn.Linear(core.head.in_features, num_classes)

    class SwinTVWrap(nn.Module):
        def __init__(self, backbone: nn.Module):
            super().__init__()
            self.backbone = backbone

        # @torch.no_grad()
        def feature(self, x: torch.Tensor) -> torch.Tensor:
            t = self.backbone.features(x)              # could be NCHW / NHWC / B,H,C,W
            if t.ndim != 4:
                raise RuntimeError(f"features() must return 4D, got {t.shape}")

            C = int(self.backbone.norm.normalized_shape[0])
            B, d1, d2, d3 = t.shape  # three spatial/chan dims in some order

            # --- Normalize to NHWC BEFORE LayerNorm ---
            if d1 == C:                 # NCHW: [B, C, H, W] -> NHWC
                t = t.permute(0, 2, 3, 1).contiguous()
            elif d3 == C:               # NHWC: [B, H, W, C] -> keep
                pass
            elif d2 == C:               # B,H,C,W -> NHWC
                t = t.permute(0, 1, 3, 2).contiguous()
            else:
                # Fallback heuristics: pick the dim most likely to be channels (usually the max)
                dims = [d1, d2, d3]
                idx = dims.index(max(dims))
                if idx == 0:            # treat as NCHW
                    t = t.permute(0, 2, 3, 1).contiguous()
                elif idx == 1:          # treat as B,H,C,W
                    t = t.permute(0, 1, 3, 2).contiguous()
                else:                   # already NHWC
                    pass

            # safety check: last dim must be C
            assert t.shape[-1] == C, f"Expect NHWC with C={C}, got {t.shape}"

            # LayerNorm at tail (expects NHWC w/ last dim = C)
            t = self.backbone.norm(t)                   # [B, H, W, C]

            # --- Back to NCHW for your JND & for avgpool/head ---
            t = t.permute(0, 3, 1, 2).contiguous()      # [B, C, H, W]
            return t

        def head(self, feat: torch.Tensor) -> torch.Tensor:
            # Use model’s own pooling & head; no extra LN here.
            x = self.backbone.avgpool(feat)  # [B, C, 1, 1]
            x = torch.flatten(x, 1)          # [B, C]
            return self.backbone.head(x)     # [B, K]


    return SwinTVWrap(core)


def make_swin_t(num_classes: int = 1000, pretrained: bool = True) -> nn.Module:
    """Swin-T (torchvision)"""
    return _build_swin_tv(size='T', num_classes=num_classes, pretrained=pretrained)


def make_swin_s(num_classes: int = 1000, pretrained: bool = True) -> nn.Module:
    """Swin-S (torchvision)"""
    return _build_swin_tv(size='S', num_classes=num_classes, pretrained=pretrained)


def make_swin_b(num_classes: int = 1000, pretrained: bool = True) -> nn.Module:
    """Swin-B (torchvision)"""
    return _build_swin_tv(size='B', num_classes=num_classes, pretrained=pretrained)