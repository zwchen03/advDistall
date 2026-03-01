"""
自监督学习损失
DINOv2风格的自监督损失
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
import numpy as np


class SupConLoss(nn.Module):
    """
    监督对比损失 (Supervised Contrastive Loss)    
    论文: Supervised Contrastive Learning
    参数:
        temperature: 温度参数，控制分布的平滑度
    """
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, features, labels=None, mask=None):
        """
        计算监督对比损失
        参数:
            features: 特征张量，shape: [batch_size, n_views, feature_dim]
                     或 [batch_size, feature_dim]
            labels: 标签张量，shape: [batch_size]
            mask: 对比mask，shape: [batch_size, batch_size]
                 如果为None，则根据labels自动生成
        返回:
            loss: 标量损失值
        """
        device = features.device
        # print("device", device)
        # 处理特征维度
        if len(features.shape) < 3:
            features = features.unsqueeze(1)
        
        batch_size = features.shape[0]
        n_views = features.shape[1]
        
        # 如果没有提供labels和mask，抛出错误
        if labels is None and mask is None:
            raise ValueError('需要提供labels或mask')
        
        features = F.normalize(features, dim=2)
        
        features = features.view(batch_size * n_views, -1)
        
        if mask is None:
            # 扩展labels以匹配多视图
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('labels数量必须等于batch_size')
            labels = labels.repeat(n_views, 1)
            
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)
        
        anchor_dot_contrast = torch.matmul(features, features.T) / self.temperature
        
        # log(exp(x) / Σexp(y)) = x - log(Σexp(y)) = (x - max) - log(Σexp(y - max))
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size * n_views).to(device)
        mask = mask * logits_mask  # 正样本mask也要排除自身
        
        exp_logits = torch.exp(logits) * logits_mask  # 排除自身
        
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        
        mask_sum = mask.sum(1)  # |P(i)| - 每个anchor的正样本数量
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask_sum + 1e-12)
        
        loss = - 1 * mean_log_prob_pos
        
        # loss = loss[mask_sum > 0].mean()
        valid_mask = mask_sum > 0
        if valid_mask.any():
            loss = loss[valid_mask].mean()
        else:
            # 当batch内不存在任意正样本对时，返回0以避免NaN
            loss = torch.zeros((), device=device, dtype=features.dtype)
        return loss


class MultiLabelSupConLoss(nn.Module):
    """
    多标签监督对比学习损失
    支持同时使用多个标签进行监督对比学习
    """
    def __init__(self,temperature: float = 0.07,label_weights:Dict[str, float] = {}):
        """
        初始化
        Args:
            temperature: 温度参数
            label_weights: 各标签的权重
        """
        super().__init__()
        self.supcon_loss = SupConLoss(temperature=temperature)
        self.label_weights = label_weights
    
    def forward(self,features: Dict[str, torch.Tensor],labels_dict: Dict[str, torch.Tensor],) -> Tuple[torch.Tensor, Dict[str, float]]:

        total_loss = 0.0
        losses = {}
        for task, task_features in features.items():
            label_tensor = labels_dict[task]

            loss = self.supcon_loss(task_features, label_tensor)
            weight = self.label_weights[task]
            total_loss = total_loss + weight * loss
            losses[task] = loss.item()
        
        return total_loss, losses

class SimCLRLoss(nn.Module):
    """
    SimCLR对比学习损失
    """
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        计算SimCLR损失
        Args:
            z1: 视图1的嵌入 (B, D)
            z2: 视图2的嵌入 (B, D)
        Returns:
            损失值
        """
        B = z1.size(0)
        
        # 合并两个视图
        z = torch.cat([z1, z2], dim=0)  # (2B, D)
        z = F.normalize(z, dim=-1)
        
        # 计算相似度矩阵
        similarity = torch.mm(z, z.t()) / self.temperature  # (2B, 2B)
        # 创建标签：正样本对为 (i, i+B) 和 (i+B, i)
        labels = torch.cat([torch.arange(B) + B, torch.arange(B)], dim=0).to(z.device)
        # 移除自身相似度
        mask = torch.eye(2 * B, device=z.device).bool()
        similarity.masked_fill_(mask, float('-inf')) # 对角线元素变成 -inf

        # 计算损失
        loss = F.cross_entropy(similarity, labels)
        
        return loss




