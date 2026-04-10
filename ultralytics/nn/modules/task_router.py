# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("TaskRouter", "DynamicTaskHead")


class TaskRouter(nn.Module):

    
    def __init__(self, in_channels, num_tasks=3, reduction=16, temperature=1.0, hard=True):

        super(TaskRouter, self).__init__()
        self.in_channels = in_channels
        self.num_tasks = num_tasks
        self.temperature = temperature
        self.hard = hard
        

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        

        hidden_dim = max(in_channels // reduction, 32)
        self.task_encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        

        self.task_selectors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, in_channels, 1),
                nn.BatchNorm2d(in_channels)
            ) for _ in range(num_tasks)
        ])
        

        self.task_embedding = nn.Parameter(torch.randn(num_tasks, hidden_dim, 1, 1))
        

        self.sparsity_weight = 0.01
        
    def forward(self, x, task_id=None, return_masks=False):

        B, C, H, W = x.shape
        

        global_context = self.global_pool(x)  # [B, C, 1, 1]
        

        task_context = self.task_encoder(global_context)  # [B, hidden_dim, 1, 1]
        

        task_names = ['rescue', 'vehicle', 'situation']
        task_features = {}
        channel_masks = {}
        

        task_indices = [task_id] if task_id is not None else range(self.num_tasks)
        
        for idx in task_indices:

            task_emb = self.task_embedding[idx].unsqueeze(0)  # [1, hidden_dim, 1, 1]
            enhanced_context = task_context + task_emb
            

            channel_scores = self.task_selectors[idx](enhanced_context)  # [B, C, 1, 1]
            

            mask = self._gumbel_sigmoid(channel_scores, self.temperature, self.hard)
            

            task_feat = x * mask  # [B, C, H, W]
            
            task_name = task_names[idx]
            task_features[task_name] = task_feat
            channel_masks[task_name] = mask
        
        if return_masks:
            return task_features, channel_masks
        return task_features
    
    def _gumbel_sigmoid(self, logits, temperature, hard):

        if self.training:

            gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
            y_soft = torch.sigmoid((logits + gumbel_noise) / temperature)
            
            if hard:

                y_hard = (y_soft > 0.5).float()
                y = y_hard - y_soft.detach() + y_soft
            else:
                y = y_soft
        else:

            y = (torch.sigmoid(logits) > 0.5).float()
        
        return y
    
    def get_sparsity_loss(self, masks):

        total_loss = 0
        for mask in masks.values():
            # L1正则化鼓励稀疏性
            total_loss += torch.mean(torch.abs(mask))
        
        return self.sparsity_weight * total_loss / len(masks)
    
    def get_channel_usage_stats(self, masks):

        stats = {}
        for task_name, mask in masks.items():

            active_channels = (mask > 0.5).float().sum(dim=1).mean()
            total_channels = mask.shape[1]
            usage_ratio = active_channels / total_channels
            
            stats[task_name] = {
                'active_channels': active_channels.item(),
                'total_channels': total_channels,
                'usage_ratio': usage_ratio.item()
            }
        
        return stats


class DynamicTaskHead(nn.Module):

    
    def __init__(self, nc=3, num_tasks=3, ch=(256, 512, 1024)):

        super(DynamicTaskHead, self).__init__()
        self.nc = nc
        self.num_tasks = num_tasks

        if isinstance(ch, int):
            ch = (ch,)
        self.ch = ch
        self.nl = len(ch)

        self.routers = nn.ModuleList([
            TaskRouter(in_channels=c, num_tasks=num_tasks, reduction=16)
            for c in ch
        ])
        

        self.reg_max = 16
        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))
        

        self.task_heads = nn.ModuleDict({
            'rescue': self._build_detection_head(ch, c2, c3),
            'vehicle': self._build_detection_head(ch, c2, c3),
            'situation': self._build_segmentation_head(ch)
        })
        
        from .block import DFL
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        self.stride = torch.zeros(self.nl)
    
    def _build_detection_head(self, ch, c2, c3):

        from .conv import Conv, DWConv
        
        return nn.ModuleDict({
            'bbox': nn.ModuleList([
                nn.Sequential(
                    Conv(x, c2, 3),
                    Conv(c2, c2, 3),
                    nn.Conv2d(c2, 4 * self.reg_max, 1)
                ) for x in ch
            ]),
            'cls': nn.ModuleList([
                nn.Sequential(
                    DWConv(x, x, 3),
                    Conv(x, c3, 1),
                    nn.Conv2d(c3, self.nc, 1)
                ) for x in ch
            ])
        })
    
    def _build_segmentation_head(self, ch):

        from .conv import Conv
        
        return nn.ModuleDict({
            'seg': nn.ModuleList([
                nn.Sequential(
                    Conv(x, x // 2, 3),
                    Conv(x // 2, x // 4, 3),
                    nn.Conv2d(x // 4, 3, 1)  # 3类分割
                ) for x in ch
            ])
        })
    
    def forward(self, x, task='all', return_routing_info=False):

        outputs = {}
        all_masks = {}
        

        if task == 'all':
            tasks = ['rescue', 'vehicle', 'situation']
        else:
            tasks = [task]
        

        for i, feat in enumerate(x):

            task_features, masks = self.routers[i](feat, task_id=None, return_masks=True)
            

            if i == 0:
                all_masks = masks
            

            for task_name in tasks:
                if task_name not in outputs:
                    outputs[task_name] = []
                
                task_feat = task_features[task_name]
                
                if task_name in ['rescue', 'vehicle']:

                    bbox_pred = self.task_heads[task_name]['bbox'][i](task_feat)
                    cls_pred = self.task_heads[task_name]['cls'][i](task_feat)
                    outputs[task_name].append(torch.cat([bbox_pred, cls_pred], 1))
                else:

                    seg_pred = self.task_heads[task_name]['seg'][i](task_feat)
                    outputs[task_name].append(seg_pred)
        
        if return_routing_info:

            routing_info = {
                'masks': all_masks,
                'stats': self.routers[0].get_channel_usage_stats(all_masks),
                'sparsity_loss': self.routers[0].get_sparsity_loss(all_masks)
            }
            return outputs, routing_info
        
        return outputs
    
    def bias_init(self):

        import math
        for task_name in ['rescue', 'vehicle']:
            for a, b, s in zip(
                self.task_heads[task_name]['bbox'],
                self.task_heads[task_name]['cls'],
                self.stride
            ):
                a[-1].bias.data[:] = 1.0
                b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)