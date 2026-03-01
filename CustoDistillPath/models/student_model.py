import torch
import torch.nn as nn
from torchvision import models
from typing import Optional, Tuple
import timm

# 特征维度除以L2范数做归一化
class L2Norm(nn.Module):
    def forward(self, x, eps = 1e-6):
        norm = x.norm(dim = 1, keepdim = True).clamp(min = eps)
        return x / norm

class StudentModel(nn.Module):
    def __init__(
        self,
        backbone: str = 'resnet18',
        pretrained: bool = True,
        teacher_dim: int = 1024*3,
        adv_model_dim: int = 2048,
    ):
        super().__init__()
        
        self.backbone_name = backbone
        self.teacher_dim = teacher_dim
        
        # 构建骨干网络
        self.backbone, backbone_dim = self._build_backbone(backbone, pretrained)
        
        # 蒸馏学习的特征投影层
        self.feature_proj = nn.Sequential(
            nn.Linear(backbone_dim, teacher_dim),
        )
        # 反向蒸馏的特征投影层
        self.feature_proj_reverse = nn.Sequential(
            nn.Linear(backbone_dim, adv_model_dim),
        )

        # ssl投影层
        proj_hidden_dim = 256
        self.ssl_out_dim = 65536 # DINO自监督学习的输出维度，和vit-pytorch保持一致
        self.ssl_proj = nn.Sequential(
            nn.Linear(backbone_dim, proj_hidden_dim),
            nn.GELU(),
            nn.Linear(proj_hidden_dim, proj_hidden_dim),
            nn.GELU(),
            L2Norm(),
            nn.Linear(proj_hidden_dim, self.ssl_out_dim),
        )

    def _build_backbone(self, backbone: str, pretrained: bool) -> Tuple[nn.Module, int]:
        # 对于ResNet，移除最后的全连接层
        weights = 'DEFAULT' if pretrained else None

        if backbone == 'resnet18':
            model = models.resnet18(weights=weights)
            dim = 512
        elif backbone == 'resnet34':
            model = models.resnet34(weights=weights)
            dim = 512
        elif backbone == 'resnet50':
            model = models.resnet50(weights=weights)
            dim = 2048
        elif backbone == 'resnet101':
            model = models.resnet101(weights=weights)
            dim = 2048
        elif backbone == 'tiny_vit_5m_224' or backbone == 'tinyvit_5m':
            # TinyViT-5M (5.4M parameters)
            model = timm.create_model('tiny_vit_5m_224', pretrained=pretrained, num_classes=0)
            dim = 320  # TinyViT-5M 的最终输出维度
            return model, dim
        elif backbone == 'tiny_vit_11m_224' or backbone == 'tinyvit_11m':
            # TinyViT-11M (11M parameters)
            model = timm.create_model('tiny_vit_11m_224', pretrained=pretrained, num_classes=0)
            dim = 448  # TinyViT-11M 的最终输出维度
            return model, dim
        elif backbone == 'tiny_vit_21m_224' or backbone == 'tinyvit_21m':
            # TinyViT-21M (21.2M parameters)
            model = timm.create_model('tiny_vit_21m_224', pretrained=pretrained, num_classes=0)
            dim = 576  # TinyViT-21M 的最终输出维度
            return model, dim

        elif backbone == 'mobilenet_v3_small':
            model = models.mobilenet_v3_small(weights=weights)
            dim = 576
            model.classifier = nn.Identity()
            return model, dim
        elif backbone == 'mobilenet_v3_large':
            model = models.mobilenet_v3_large(weights=weights)
            dim = 960
            model.classifier = nn.Identity()
            return model, dim
        elif backbone.startswith('vit'):
            # 使用timm创建ViT
            model = timm.create_model(backbone, pretrained=pretrained)
            dim = model.head.in_features
            model.head = nn.Identity()
            return model, dim
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        # 对于ResNet，移除最后的全连接层
        model.fc = nn.Identity()
        
        return model, dim
    
    def forward(self, x, local_image_one=None, local_image_two=None) -> torch.Tensor:
        # 获取蒸馏特征和对抗特征
        features, features_adv = self.get_features_and_adv_features(x)
        # 获取SSL特征
        features_ssl_one, features_ssl_two = self.get_ssl_features(local_image_one, local_image_two)
        return features, features_adv, features_ssl_one, features_ssl_two
            
    def get_features_and_adv_features(self, x: torch.Tensor) -> torch.Tensor:
        backbone_features = self.backbone(x)  # (B, backbone_dim)

        features = self.feature_proj(backbone_features)
        features_adv = self.feature_proj_reverse(backbone_features)
        return features, features_adv
        
    def get_ssl_features(self, image_one, image_two) -> torch.Tensor:
        # 当不使用SSL时，返回标量零张量用于虚拟损失计算
        if image_one is None or image_two is None:
            device = next(self.parameters()).device
            dummy_tensor = torch.tensor(0.0, device=device)
            return dummy_tensor, dummy_tensor

        backbone_features = self.backbone(image_one)  # (B, backbone_dim)
        ssl_features_one = self.ssl_proj(backbone_features)

        backbone_features = self.backbone(image_two)  # (B, backbone_dim)
        ssl_features_two = self.ssl_proj(backbone_features)
        
        return ssl_features_one, ssl_features_two
