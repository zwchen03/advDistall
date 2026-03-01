"""
蒸馏损失函数
从教师模型学习知识
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """
    特征蒸馏损失类，支持多种蒸馏策略
    Args:
        loss_type: 损失类型 ['mse', 'cosine', 'kl']
        normalize: 是否对特征进行归一化
        temperature: 温度参数（用于attention和kl损失）
    """
    def __init__(
        self,
        loss_type='mse',
        normalize=False,
        temperature=1.0,
    ):
        super(DistillationLoss, self).__init__()
        
        self.loss_type = loss_type
        self.normalize = normalize
        self.temperature = temperature
    
    def forward(self, student_features, teacher_features):
        """
        计算特征蒸馏损失
        Args:
            student_features: 学生模型特征 (B, C, H, W) 或 (B, C)
            teacher_features: 教师模型特征 (B, C, H, W) 或 (B, C)
        Returns:
            loss: 蒸馏损失值
        """
        # 特征归一化
        if self.normalize:
            student_features = F.normalize(student_features, dim=1)
            teacher_features = F.normalize(teacher_features, dim=1)
        
        # 计算不同类型的损失
        if self.loss_type == 'mse':
            loss = self._mse_loss(student_features, teacher_features)
        elif self.loss_type == 'cosine':
            loss = self._cosine_loss(student_features, teacher_features)
        elif self.loss_type == 'kl':
            loss = self._kl_loss(student_features, teacher_features)
        else:
            raise ValueError(f"不支持的损失类型: {self.loss_type}")
        
        return loss
    
    def _mse_loss(self, student, teacher):
        """MSE损失 - 最常用的特征蒸馏损失"""
        return F.mse_loss(student, teacher)
    
    def _cosine_loss(self, student, teacher):
        """余弦相似度损失 - 关注方向而非幅度"""
        if len(student.shape) == 4:  # (B, C, H, W)
            student = student.view(student.size(0), student.size(1), -1)
            teacher = teacher.view(teacher.size(0), teacher.size(1), -1)
        # 计算余弦相似度
        cos_sim = F.cosine_similarity(student, teacher, dim=1)
        # 转换为损失（1 - 相似度）
        loss = (1 - cos_sim).mean()
        return loss
    
    def _kl_loss(self, student, teacher):
        """KL散度损失 - 适用于概率分布"""
        # 将特征转换为概率分布
        student_prob = F.softmax(student.view(student.size(0), -1) / self.temperature, dim=1)
        teacher_prob = F.softmax(teacher.view(teacher.size(0), -1) / self.temperature, dim=1)
        loss = F.kl_div(
            student_prob.log(),
            teacher_prob,
            reduction='batchmean'
        ) * (self.temperature ** 2)
        
        return loss
    
