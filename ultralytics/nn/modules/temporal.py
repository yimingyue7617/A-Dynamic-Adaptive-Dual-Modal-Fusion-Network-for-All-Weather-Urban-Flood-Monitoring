# Ultralytics YOLO 🚀, AGPL-3.0 license
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightTemporalModule(nn.Module):
    def __init__(self, c1, num_scales=3, reduction=8):
        super().__init__()
        self.c1 = c1
        self.num_scales = num_scales
        c_ = max(c1 // reduction, 16)
        

        self.multi_scale_convs = nn.ModuleList()
        dilations = [1, 2, 4][:num_scales]
        
        for d in dilations:
            branch = nn.Sequential(

                nn.Conv2d(c1, c1, 3, 1, padding=d, dilation=d, 
                         groups=c1, bias=False),
                nn.GroupNorm(min(32, c1), c1),
                nn.SiLU(inplace=True),
            )
            self.multi_scale_convs.append(branch)
        

        self.scale_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c_, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_, num_scales, 1),
            nn.Softmax(dim=1),
        )
        

        self.pointwise = nn.Sequential(
            nn.Conv2d(c1, c1, 1, bias=False),
            nn.GroupNorm(min(32, c1), c1),
        )
        

        self.scale = nn.Parameter(torch.ones(1) * 0.1)
        
    def forward(self, x):
        scale_weights = self.scale_attention(x)

        multi_scale_feats = []
        for conv in self.multi_scale_convs:
            multi_scale_feats.append(conv(x))
        

        fused = torch.zeros_like(x)
        for i, feat in enumerate(multi_scale_feats):
            w = scale_weights[:, i:i+1, :, :]  # [B, 1, 1, 1]
            fused = fused + w * feat
        

        enhanced = self.pointwise(fused)
        

        return x + self.scale * enhanced


__all__ = ['LightweightTemporalModule']
