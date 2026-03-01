"""
工具函数模块
包含数据加载、评估指标计算等通用功能
"""

import os
import h5py
import numpy as np
import pandas as pd
import yaml
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
import torch
import time


def load_config(config_path: str = "config.yaml") -> dict:
    """
    加载YAML配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        配置字典
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def load_h5_features(h5_path: str) -> np.ndarray:
    """
    从H5文件加载特征
    Args:
        h5_path: H5文件路径
        
    Returns:
        特征数组 [N, D]
    """
    with h5py.File(h5_path, 'r') as f:
        # 尝试常见的key名称
        possible_keys = ['features', 'feats', 'embeddings', 'data']
        
        for key in possible_keys:
            if key in f.keys():
                features = f[key][:]
                return features
        
        # 如果没有找到，使用第一个key
        first_key = list(f.keys())[0]
        features = f[first_key][:]
        return features


def load_labels_from_csv(
    csv_path: str,
    slide_id_col: str = "slide_id",
    label_col: str = "label",
    set_col: Optional[str] = None
) -> Tuple[Dict[str, int], Optional[Dict[str, str]]]:
    """
    从CSV文件加载标签和Set信息
    Args:
        csv_path: CSV文件路径
        slide_id_col: slide ID列名
        label_col: 标签列名
        set_col: Set列名（可选）
    Returns:
        label_dict: slide_id到标签的映射字典
        set_dict: slide_id到Set的映射字典（如果set_col不为None）
    """
    # 根据文件扩展名决定读取方式
    if csv_path.endswith('.xlsx') or csv_path.endswith('.xls'):
        df = pd.read_excel(csv_path)
    else:
        df = pd.read_csv(csv_path)
    
    label_mapping = {'ADH':0,'DCIS':1,'FEA':2,'IC':3,'N':4,'PB':5,'UDH':6}
    labels = df[label_col].map(label_mapping).astype(int)

    unmapped_labels = df[label_col][labels.isna()].unique()
    if len(unmapped_labels) > 0:
        raise ValueError(f"发现未映射的标签: {unmapped_labels.tolist()}, 请在label_mapping中添加这些标签的映射")
    
    label_dict = dict(zip(df[slide_id_col].astype(str), labels.astype(int)))

    set_dict = None
    if set_col is not None and set_col in df.columns:
        set_dict = dict(zip(df[slide_id_col].astype(str), df[set_col].astype(str)))
    return label_dict, set_dict


def get_slide_ids_from_feature_dir(feature_dir: str) -> List[str]:
    """
    获取特征目录下所有slide的ID
    Args:
        feature_dir: 特征文件目录
        
    Returns:
        slide ID列表
    """
    slide_ids = []
    for f in os.listdir(feature_dir):
        if f.endswith('.h5'):
            slide_id = os.path.splitext(f)[0] # 去掉.h5
            slide_ids.append(slide_id)
    return sorted(slide_ids)


def load_dataset(
    feature_dir: str,
    label_dict: Dict[str, int],
    pooling: str = "mean"
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    加载数据集并进行pooling
    Args:
        feature_dir: 特征文件目录
        label_dict: 标签字典
        pooling: pooling方式 ("mean" 或 "max")
        
    Returns:
        X: 特征数组 [num_slides, feature_dim]
        y: 标签数组 [num_slides]
        slide_ids: slide ID列表
    """
    X_list = []
    y_list = []
    valid_slide_ids = []
    
    slide_ids = get_slide_ids_from_feature_dir(feature_dir)
    
    for slide_id in slide_ids:
        if slide_id not in label_dict:
            print(f"警告: slide {slide_id} 没有对应的标签，跳过")
            continue
            
        h5_path = os.path.join(feature_dir, f"{slide_id}.h5")
        features = load_h5_features(h5_path)  # [N, D]
        
        # 应用pooling
        if pooling == "mean":
            pooled_feat = np.mean(features, axis=0)
        elif pooling == "max":
            pooled_feat = np.max(features, axis=0)
        else:
            raise ValueError(f"不支持的pooling方式: {pooling}")
        
        X_list.append(pooled_feat)
        y_list.append(label_dict[slide_id])
        valid_slide_ids.append(slide_id)
    
    X = np.stack(X_list, axis=0)
    y = np.array(y_list)
    
    return X, y, valid_slide_ids


def load_mil_dataset(
    feature_dir: str,
    label_dict: Dict[str, int],
    set_dict: Optional[Dict[str, str]] = None
) -> Tuple[List[np.ndarray], np.ndarray, List[str], Optional[List[str]]]:
    """
    加载MIL数据集（不进行pooling，保留所有patch特征）
    
    Args:
        feature_dir: 特征文件目录
        label_dict: 标签字典
        set_dict: Set字典（可选）
        
    Returns:
        features_list: 每个slide的特征列表
        labels: 标签数组
        slide_ids: slide ID列表
        sets: Set列表（如果set_dict不为None）
    """
    features_list = []
    labels = []
    valid_slide_ids = []
    sets = [] if set_dict is not None else None
    
    slide_ids = get_slide_ids_from_feature_dir(feature_dir)
    
    print(f"\n{'='*60}")
    print(f"正在从磁盘加载 {len(slide_ids)} 个slides的特征文件...")
    print(f"特征目录: {feature_dir}")
    print(f"{'='*60}")
    
    # 添加进度条
    from tqdm import tqdm
    start_time = time.time()
    
    for slide_id in tqdm(slide_ids, desc="加载特征", unit="slide", ncols=100):
        if slide_id not in label_dict:
            continue
            
        h5_path = os.path.join(feature_dir, f"{slide_id}.h5")
        features = load_h5_features(h5_path)  # [N, D]
        
        features_list.append(features)
        labels.append(label_dict[slide_id])
        valid_slide_ids.append(slide_id)
        
        
        if set_dict is not None:
            sets.append(set_dict.get(slide_id, "Unknown"))
    
    labels = np.array(labels)
    elapsed_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print(f"  - 成功加载: {len(valid_slide_ids)} 个slides")
    print(f"  - 加载耗时: {elapsed_time:.1f} 秒")
    print(f"  - 平均速度: {len(valid_slide_ids)/elapsed_time:.1f} slides/秒")
    print(f"{'='*60}\n")
    
    return features_list, labels, valid_slide_ids, sets


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    计算评估指标（支持二分类和多分类）
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率（二分类时为[N,]，多分类时为[N, num_classes]）
        
    Returns:
        包含各项指标的字典
    """
    metrics = {}
    
    # Accuracy
    from sklearn.metrics import accuracy_score, f1_score
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    
    # Balanced Accuracy
    metrics['bacc'] = balanced_accuracy_score(y_true, y_pred)
    
    # Weighted F1 Score
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # AUC
    if y_prob is not None:
        try:
            # 判断是二分类还是多分类
            n_classes = len(np.unique(y_true))
            if n_classes == 2:
                # 二分类：y_prob应该是正类的概率
                if y_prob.ndim == 2:
                    y_prob = y_prob[:, 1]
                metrics['auc'] = roc_auc_score(y_true, y_prob)
            else:
                # 多分类：使用ovr策略，y_prob应该是[N, num_classes]
                metrics['auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
        except ValueError as e:
            metrics['auc'] = float('nan')
    else:
        metrics['auc'] = float('nan')
        

    return metrics


def set_seed(seed: int):
    """
    设置随机种子
    Args:
        seed: 随机种子
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_logger(save_dir: str, name: str = "train", dataset_name: Optional[str] = None) -> logging.Logger:
    """
    设置日志记录器，同时输出到控制台和文件
    
    Args:
        save_dir: 日志保存目录
        name: 日志名称
        dataset_name: 数据集名称（可选），用于日志文件名
        
    Returns:
        logging.Logger: 日志记录器
    """
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # 避免重复添加handler
    if not logger.handlers:
        # 创建文件处理器
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if dataset_name:
            log_path = os.path.join(save_dir, f"{dataset_name}_{name}_{timestamp}.log")
        else:
            log_path = os.path.join(save_dir, f"{name}_{timestamp}.log")
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # 定义输出格式
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 添加处理器
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
    return logger
