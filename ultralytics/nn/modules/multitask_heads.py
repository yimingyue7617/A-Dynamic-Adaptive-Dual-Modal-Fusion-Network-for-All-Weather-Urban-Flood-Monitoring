# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .conv import Conv, DWConv
from .block import DFL, C2f, Bottleneck
from .head import Detect

__all__ = (
    "SpatialAttention",
    "RescueDetectionHead", 
    "VehicleAssessmentHead",
    "SituationSegmentationHead",
    "MultiTaskHead",
    "ImprovedFocalLoss",
    "EdgeAwareLoss"
)


class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):

        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]
        x_cat = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]
        attention = self.sigmoid(self.conv1(x_cat))  # [B, 1, H, W]
        return x * attention


class ChannelAttention(nn.Module):

    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class RescueDetectionHead(nn.Module):

    def __init__(self, nc=3, ch=(256, 512, 1024), use_high_res=True):

        super(RescueDetectionHead, self).__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        

        self.spatial_attn = nn.ModuleList([
            SpatialAttention(kernel_size=7) for _ in range(self.nl)
        ])
        

        self.channel_attn = nn.ModuleList([
            ChannelAttention(x) for x in ch
        ])
        

        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))
        
        # 边界框回归头 - 针对小目标优化
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c2, 3),
                Conv(c2, c2, 3),
                Conv(c2, c2, 3),  # 额外的卷积层提升小目标检测
                nn.Conv2d(c2, 4 * self.reg_max, 1)
            ) for x in ch
        )
        

        self.cv3 = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                Conv(x, c3, 1),
                DWConv(c3, c3, 3),
                Conv(c3, c3, 1),
                nn.Conv2d(c3, self.nc, 1)
            ) for x in ch
        )
        
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        self.stride = torch.zeros(self.nl)
    
    def forward(self, x):

        outputs = []
        for i in range(self.nl):

            feat = self.channel_attn[i](x[i])
            feat = self.spatial_attn[i](feat)
            

            box_pred = self.cv2[i](feat)
            cls_pred = self.cv3[i](feat)
            
            outputs.append(torch.cat([box_pred, cls_pred], 1))
        
        return outputs
    
    def bias_init(self):

        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 1.0

            b[-1].bias.data[:self.nc] = math.log(8 / self.nc / (640 / s) ** 2)


class VehicleAssessmentHead(nn.Module):

    def __init__(self, nc=3, ch=(256, 512, 1024), num_states=3):

        super(VehicleAssessmentHead, self).__init__()
        self.nc = nc
        self.nl = len(ch)
        self.num_states = num_states
        self.reg_max = 16
        self.no = nc + self.reg_max * 4 + num_states  # 增加状态分类输出
        
        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))
        c4 = max(ch[0] // 4, num_states)
        

        self.rgb_branch = nn.ModuleList(
            nn.Sequential(
                Conv(x, x // 2, 3),
                Conv(x // 2, x // 2, 3)
            ) for x in ch
        )
        

        self.ir_branch = nn.ModuleList(
            nn.Sequential(
                Conv(x, x // 2, 3),
                Conv(x // 2, x // 2, 3)
            ) for x in ch
        )
        

        self.fusion = nn.ModuleList(
            Conv(x, x, 1) for x in ch
        )
        

        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c2, 3),
                Conv(c2, c2, 3),
                nn.Conv2d(c2, 4 * self.reg_max, 1)
            ) for x in ch
        )
        

        self.cv3 = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                Conv(x, c3, 1),
                DWConv(c3, c3, 3),
                Conv(c3, c3, 1),
                nn.Conv2d(c3, self.nc, 1)
            ) for x in ch
        )
        

        self.cv4 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c4, 3),
                Conv(c4, c4, 3),
                nn.Conv2d(c4, self.num_states, 1)
            ) for x in ch
        )
        
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        self.stride = torch.zeros(self.nl)
    
    def forward(self, x, rgb_features=None, ir_features=None):

        outputs = []
        for i in range(self.nl):
            feat = x[i]
            

            if rgb_features is not None and ir_features is not None:
                rgb_feat = self.rgb_branch[i](rgb_features[i])
                ir_feat = self.ir_branch[i](ir_features[i])
                feat = self.fusion[i](torch.cat([rgb_feat, ir_feat], dim=1))
            

            box_pred = self.cv2[i](feat)
            cls_pred = self.cv3[i](feat)
            state_pred = self.cv4[i](feat)
            
            outputs.append(torch.cat([box_pred, cls_pred, state_pred], 1))
        
        return outputs
    
    def bias_init(self):

        for a, b, c, s in zip(self.cv2, self.cv3, self.cv4, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)
            c[-1].bias.data[:self.num_states] = 0.0


class SituationSegmentationHead(nn.Module):

    def __init__(self, nc=3, ch=(256, 512, 1024), seg_classes=3):

        super(SituationSegmentationHead, self).__init__()
        self.nc = nc
        self.nl = len(ch)
        self.seg_classes = seg_classes
        

        self.rgb_edge = nn.ModuleList([
            nn.Sequential(
                Conv(x, x // 4, 3),
                Conv(x // 4, x // 4, 3),
                nn.Conv2d(x // 4, 1, 1)  # 边缘图
            ) for x in ch
        ])
        

        self.ir_edge = nn.ModuleList([
            nn.Sequential(
                Conv(x, x // 4, 3),
                Conv(x // 4, x // 4, 3),
                nn.Conv2d(x // 4, 1, 1)  # 边缘图
            ) for x in ch
        ])
        

        self.edge_fusion = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(2, 16, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, 1),
                nn.Sigmoid()
            ) for _ in range(self.nl)
        ])
        

        self.seg_conv = nn.ModuleList([
            nn.Sequential(
                Conv(x, x // 2, 3),
                Conv(x // 2, x // 2, 3),
                Conv(x // 2, x // 4, 3)
            ) for x in ch
        ])
        

        self.upsample = nn.ModuleList([
            nn.ConvTranspose2d(ch[i] // 4, ch[i] // 4, 2, 2) 
            for i in range(self.nl - 1)
        ])
        

        self.seg_head = nn.Sequential(
            Conv(ch[0] // 4, 64, 3),
            Conv(64, 64, 3),
            nn.Conv2d(64, seg_classes, 1)
        )
        

        self.edge_attn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x, rgb_features=None, ir_features=None):


        edge_maps = []
        seg_features = []
        

        for i in range(self.nl):

            if rgb_features is not None and ir_features is not None:
                rgb_edge = self.rgb_edge[i](rgb_features[i])
                ir_edge = self.ir_edge[i](ir_features[i])

                edge = self.edge_fusion[i](torch.cat([rgb_edge, ir_edge], dim=1))
            else:
                edge = None
            
            edge_maps.append(edge)
            

            seg_feat = self.seg_conv[i](x[i])
            

            if edge is not None:
                edge_attention = self.edge_attn(edge)
                seg_feat = seg_feat * edge_attention
            
            seg_features.append(seg_feat)
        

        fused_feat = seg_features[-1]
        for i in range(self.nl - 2, -1, -1):
            fused_feat = self.upsample[i](fused_feat)

            if fused_feat.shape[2:] != seg_features[i].shape[2:]:
                fused_feat = F.interpolate(
                    fused_feat, 
                    size=seg_features[i].shape[2:], 
                    mode='bilinear', 
                    align_corners=False
                )
            fused_feat = fused_feat + seg_features[i]
        

        seg_output = self.seg_head(fused_feat)
        
        return seg_output, edge_maps


class MultiTaskHead(nn.Module):

    def __init__(self, nc=3, ch=(256, 512, 1024)):
        super(MultiTaskHead, self).__init__()
        
        self.rescue_head = RescueDetectionHead(nc=nc, ch=ch)
        self.vehicle_head = VehicleAssessmentHead(nc=nc, ch=ch)
        self.situation_head = SituationSegmentationHead(nc=nc, ch=ch)
    
    def forward(self, x, rgb_features=None, ir_features=None, task='all'):

        outputs = {}
        
        if task in ['rescue', 'all']:
            outputs['rescue'] = self.rescue_head(x)
        
        if task in ['vehicle', 'all']:
            outputs['vehicle'] = self.vehicle_head(x, rgb_features, ir_features)
        
        if task in ['situation', 'all']:
            seg_output, edge_maps = self.situation_head(x, rgb_features, ir_features)
            outputs['situation'] = {'segmentation': seg_output, 'edges': edge_maps}
        
        return outputs
    
    def bias_init(self):

        self.rescue_head.bias_init()
        self.vehicle_head.bias_init()


class ImprovedFocalLoss(nn.Module):

    def __init__(self, alpha=0.25, gamma=2.0, small_target_weight=3.0):
        super(ImprovedFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.small_target_weight = small_target_weight
    
    def forward(self, pred, target, target_size=None):

        pred_sigmoid = pred.sigmoid()
        ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        p_t = pred_sigmoid * target + (1 - pred_sigmoid) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma
        

        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_loss = alpha_t * focal_weight * ce_loss
        

        if target_size is not None:

            area_weight = torch.ones_like(focal_loss)
            for i, sizes in enumerate(target_size):
                for size in sizes:
                    if size < 32 * 32:
                        area_weight[i] *= self.small_target_weight
            focal_loss = focal_loss * area_weight
        
        return focal_loss.mean()


class EdgeAwareLoss(nn.Module):

    def __init__(self, edge_weight=0.5):
        super(EdgeAwareLoss, self).__init__()
        self.edge_weight = edge_weight
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, seg_pred, seg_target, edge_pred, edge_target):

        seg_loss = self.ce_loss(seg_pred, seg_target)
        

        edge_loss = F.binary_cross_entropy_with_logits(edge_pred, edge_target)
        

        seg_edges = self.extract_edges(seg_pred.argmax(dim=1, keepdim=True).float())
        edge_consistency_loss = F.mse_loss(seg_edges, edge_pred.sigmoid())
        

        total_loss = seg_loss + self.edge_weight * (edge_loss + edge_consistency_loss)
        
        return total_loss
    
    @staticmethod
    def extract_edges(seg_map):

        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=seg_map.dtype, device=seg_map.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=seg_map.dtype, device=seg_map.device).view(1, 1, 3, 3)
        
        edge_x = F.conv2d(seg_map, sobel_x, padding=1)
        edge_y = F.conv2d(seg_map, sobel_y, padding=1)
        
        edges = torch.sqrt(edge_x ** 2 + edge_y ** 2)
        edges = (edges - edges.min()) / (edges.max() - edges.min() + 1e-8)
        
        return edges