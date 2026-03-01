import numpy as np
from sklearn import metrics
import torch
import warnings

def regular_evaluation(y_scores, y_label, num_classes=None): # 用于多分类评估
    """
    计算平衡准确率和宏平均F1分数
    Args:
        y_scores: 预测的logits (torch.Tensor 或 numpy.ndarray)
        y_label: 真实标签 (torch.Tensor 或 numpy.ndarray)
        num_classes: 类别总数，用于避免sklearn警告 (可选但推荐)
    Returns:
        bacc: 平衡准确率
        macro_f1: 宏平均F1分数
    """
    # 将 PyTorch 张量转换为 numpy 数组
    if isinstance(y_scores, torch.Tensor):
        # 如果是BF16，必须先转为FP32，因为numpy不支持BF16
        y_scores = y_scores.detach().float().cpu().numpy()
    if isinstance(y_label, torch.Tensor):
        y_label = y_label.detach().cpu().numpy()
    
    y_pred = np.argmax(y_scores, axis=1)
    
    # 抑制 sklearn 警告（训练早期某些批次可能不包含所有类别，这是正常现象）
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='y_pred contains classes not in y_true')
        
        if num_classes is not None:
            labels = np.arange(num_classes)
            bacc = metrics.balanced_accuracy_score(y_label, y_pred)
            macro_f1 = metrics.f1_score(y_label, y_pred, average='macro', labels=labels, zero_division=0)
        else:
            bacc = metrics.balanced_accuracy_score(y_label, y_pred)
            macro_f1 = metrics.f1_score(y_label, y_pred, average='macro', zero_division=0)
    
    return bacc, macro_f1