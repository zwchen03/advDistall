import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, Optional, Tuple

class AdversarialModel(nn.Module):
    """
    对抗模型：多任务分类（可配置的监督标签）
    用于提取应该被去除的"噪音"特征
    训练方式：
    - SupCon Loss: 使用多个投影头的输出（每个任务独立的投影空间）
    - CE Loss: 直接从共享特征到分类器
    支持通过任务配置动态创建多个任务头
    """
    def __init__(self, 
                 task_num_classes: Dict[str, int],
                 backbone: str = 'resnet50',
                 pretrained: bool = True,
                 dropout: float = 0.3):
        """
        Args:
            task_num_classes: 每个任务的类别数，格式为 {task_name: num_classes}
            backbone: 骨干网络类型
            pretrained: 是否使用预训练权重
            dropout: Dropout比率
        """
        super().__init__()
        
        if not task_num_classes:
            raise ValueError("必须提供 task_num_classes，不能为空")
        self.backbone_name = backbone
        self.task_num_classes = task_num_classes
        self.task_names = list(task_num_classes.keys())
        self.dropout = dropout
        
        # 构建骨干网络
        weights = 'DEFAULT' if pretrained else None
        
        if backbone == 'resnet18':
            self.backbone = models.resnet18(weights=weights)
            backbone_dim = 512
        elif backbone == 'resnet34':
            self.backbone = models.resnet34(weights=weights)
            backbone_dim = 512
        elif backbone == 'resnet50':
            self.backbone = models.resnet50(weights=weights)
            backbone_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.backbone.fc = nn.Identity()
        self.backbone_dim = backbone_dim

        # 动态创建每个任务的投影头（用于对比学习）
        self.projection_heads = nn.ModuleDict()
        for task_name in self.task_names:
            self.projection_heads[task_name] = nn.Sequential(
                nn.Linear(backbone_dim, backbone_dim),
                nn.ReLU(inplace=True),
                nn.Linear(backbone_dim, 128),
            )
        # 动态创建每个任务的分类头
        self.classifiers = nn.ModuleDict()
        for task_name, num_classes in self.task_num_classes.items():
            self.classifiers[task_name] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(backbone_dim, num_classes)
            )
    
    def get_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """获取所有任务的投影特征"""
        features = self.backbone(x)
        features_all = {}
        for task_name in self.task_names:
            features_all[task_name] = self.projection_heads[task_name](features)
        return features_all
    
    def get_logits(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """获取所有任务的logits"""
        features = self.backbone(x)
        # features_detached = features.detach()
        features_detached = features
        logits = {}
        for task_name in self.task_names:
            logits[task_name] = self.classifiers[task_name](features_detached)
        return logits
    
    def get_features_and_logits(self, x: torch.Tensor):
        """一次前向传播同时获取特征和logits（优化验证效率）"""
        backbone_features = self.backbone(x)
        # 获取投影特征
        features_all = {}
        for task_name in self.task_names:
            features_all[task_name] = self.projection_heads[task_name](backbone_features)
        # 获取logits（从detached features）
        # backbone_features_detached = backbone_features.detach()
        backbone_features_detached = backbone_features
        logits = {}
        for task_name in self.task_names:
            logits[task_name] = self.classifiers[task_name](backbone_features_detached)
        
        return features_all, logits

    def forward(self, x: torch.Tensor, return_features: bool = False):
        # features = self.backbone(x)  # (B, backbone_dim)
        features_all, logits = self.get_features_and_logits(x)
        return features_all, logits

    def freeze(self):
        """冻结所有参数"""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()
    
    def unfreeze(self):
        """解冻所有参数"""
        for param in self.parameters():
            param.requires_grad = True
        self.train()



class GradientReversalLayer(torch.autograd.Function):
    """梯度反转层：前向传播不变，反向传播时反转梯度"""
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GradientReversal(nn.Module):
    """梯度反转模块"""
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalLayer.apply(x, self.alpha)
    
    def set_alpha(self, alpha: float):
        self.alpha = alpha
