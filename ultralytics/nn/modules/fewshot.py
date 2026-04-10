# Ultralytics YOLO 🚀, AGPL-3.0 license
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightFewShotModule(nn.Module):
    def __init__(self, c1, num_prototypes=5, embed_dim=64):
        super().__init__()
        self.c1 = c1
        self.num_prototypes = num_prototypes
        self.embed_dim = embed_dim
        

        self.proj_down = nn.Sequential(
            nn.Conv2d(c1, embed_dim, 1, bias=False),
            nn.GroupNorm(min(8, embed_dim), embed_dim),
            nn.SiLU(inplace=True),
        )
        

        self.prototypes = nn.Parameter(
            torch.randn(num_prototypes, embed_dim) * 0.02
        )
        

        self.proj_up = nn.Sequential(
            nn.Conv2d(embed_dim, c1, 1, bias=False),
            nn.GroupNorm(min(32, c1), c1),
        )
        

        self.scale = nn.Parameter(torch.ones(1) * 0.1)
        
    def forward(self, x):

        B, C, H, W = x.shape
        

        embed_feat = self.proj_down(x)  # [B, embed_dim, H, W]
        

        embed_flat = embed_feat.view(B, self.embed_dim, -1).permute(0, 2, 1)  # [B, H*W, embed_dim]
        

        embed_norm = F.normalize(embed_flat, dim=2)  # [B, H*W, embed_dim]
        proto_norm = F.normalize(self.prototypes, dim=1)  # [num_prototypes, embed_dim]
        

        similarity = torch.matmul(embed_norm, proto_norm.t())
        

        attn_weights = F.softmax(similarity * 5.0, dim=2)  # 温度系数5
        

        proto_feat = torch.matmul(attn_weights, self.prototypes)  # [B, H*W, embed_dim]
        proto_feat = proto_feat.permute(0, 2, 1).view(B, self.embed_dim, H, W)
        

        enhanced = self.proj_up(proto_feat)  # [B, C, H, W]
        

        return x + self.scale * enhanced


__all__ = ['LightweightFewShotModule']
