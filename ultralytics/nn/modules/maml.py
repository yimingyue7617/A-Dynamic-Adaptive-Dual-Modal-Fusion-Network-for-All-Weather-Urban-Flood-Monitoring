# Ultralytics YOLO 🚀, AGPL-3.0 license
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightMAML(nn.Module):

    
    def __init__(self, c1, num_conditions=4, reduction=8):
        super().__init__()
        self.c1 = c1
        self.num_conditions = num_conditions
        c_ = max(c1 // reduction, 16)
        

        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c1, c_, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_, num_conditions),
            nn.Softmax(dim=1),
        )
        

        self.condition_weights = nn.Parameter(
            torch.randn(num_conditions, c1) * 0.02
        )
        

        self.condition_bias = nn.Parameter(
            torch.zeros(num_conditions, c1)
        )
        

        self.adapt_strength = nn.Parameter(torch.ones(1) * 0.1)
        
    def forward(self, x):

        B, C, H, W = x.shape
        

        route_weights = self.router(x)

        # route_weights: [B, num_conditions]
        # condition_weights: [num_conditions, C]
        # -> combined_scale: [B, C]
        combined_scale = torch.matmul(route_weights, self.condition_weights)  # [B, C]
        combined_bias = torch.matmul(route_weights, self.condition_bias)      # [B, C]
        

        scale = torch.sigmoid(combined_scale).unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        bias = combined_bias.unsqueeze(-1).unsqueeze(-1)                     # [B, C, 1, 1]
        

        out = x * (1 + self.adapt_strength * (scale - 0.5)) + self.adapt_strength * bias * 0.01
        
        return out


__all__ = ['LightweightMAML']
