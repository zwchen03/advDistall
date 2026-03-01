# 损失函数模块
from .ssl_loss import SupConLoss, MultiLabelSupConLoss,SimCLRLoss
from .distillation_loss import DistillationLoss
from .dino import Dino
__all__ = [
    'SupConLoss',
    'MultiLabelSupConLoss',
    'SimCLRLoss',
    'DistillationLoss',
    'Dino',
]

