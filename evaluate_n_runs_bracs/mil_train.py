import os
import argparse
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from utils import (
    load_config,
    load_labels_from_csv,
    load_mil_dataset,
    calculate_metrics,
    set_seed,
    setup_logger
)
from mil_model import build_mil_model


class MILDataset(Dataset):
    def __init__(self, features_list, labels):
        """
        初始化数据集
        Args:
            features_list: 每个slide的特征列表
            labels: 标签数组
        """
        self.features_list = features_list
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        features = torch.from_numpy(self.features_list[idx]).float()
        label = torch.tensor(self.labels[idx]).long()
        return features, label


def collate_fn(batch):
    """
    自定义collate函数，处理不同大小的bag
    使用padding将不同大小的bag对齐，以便批量处理
    Args:
        batch: 批次数据       
    Returns:
        features_padded: padding后的特征张量 [batch_size, max_bag_size, feature_dim]
        labels: 标签张量 [batch_size]
        bag_sizes: 每个bag的实际大小 [batch_size]
    """
    features_list = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])
    
    # 获取batch中最大的bag大小
    bag_sizes = torch.tensor([f.size(0) for f in features_list], dtype=torch.long)
    max_bag_size = bag_sizes.max().item()
    feature_dim = features_list[0].size(1)
    
    # 创建padding后的张量（使用零值padding）
    features_padded = torch.zeros(len(batch), max_bag_size, feature_dim, dtype=features_list[0].dtype)
    for i, features in enumerate(features_list):
        features_padded[i, :features.size(0), :] = features
    
    return features_padded, labels, bag_sizes


def train_one_epoch(model, dataloader, criterion, optimizer, device, use_amp=True):
    """
    训练一个epoch
    Args:
        model: 模型
        dataloader: 数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备
        use_amp: 是否使用BF16混合精度训练
    Returns:
        loss: 平均损失
        bacc: Balanced Accuracy
        auc: AUC
    """
    model.train()
    total_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []
    
    for features_padded, labels, bag_sizes in dataloader:
        # 将整个batch一次性移到GPU
        features_padded = features_padded.to(device)
        labels = labels.to(device)
        bag_sizes = bag_sizes.to(device)
        
        optimizer.zero_grad()
        
        if use_amp:
            # 使用BF16混合精度训练
            with torch.amp.autocast(device_type='cuda',dtype=torch.bfloat16):
                logits = model(features_padded, bag_sizes)  # [batch_size, num_classes]
                loss = criterion(logits, labels)
            
            loss.backward()
            optimizer.step()
        else:
            # 标准FP32训练
            logits = model(features_padded, bag_sizes)  # [batch_size, num_classes]
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        
        # 多分类：获取所有类别的概率
        with torch.no_grad():
            probs = torch.softmax(logits.float(), dim=1)  # 确保用float32计算softmax
            preds = torch.argmax(logits, dim=1)
        
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    # 多分类：all_probs需要拼接为[N, num_classes]的数组
    all_probs = np.vstack(all_probs) if all_probs else None
    
    metrics = calculate_metrics(
        np.array(all_labels),
        np.array(all_preds),
        all_probs
    )
    
    return avg_loss, metrics['bacc'], metrics['auc'], metrics['f1_weighted']


def test(model, dataloader, criterion, device, use_amp=True):
    """
    Args:
        model: 模型
        dataloader: 数据加载器
        criterion: 损失函数
        device: 设备
        use_amp: 是否使用BF16混合精度
        
    Returns:
        loss: 平均损失
        bacc: Balanced Accuracy
        auc: AUC
    """
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.inference_mode():
        for features_padded, labels, bag_sizes in dataloader:
            # 将整个batch一次性移到GPU
            features_padded = features_padded.to(device)
            labels = labels.to(device)
            bag_sizes = bag_sizes.to(device)
            
            if use_amp:
                # 使用BF16混合精度推理
                with torch.amp.autocast(device_type='cuda',dtype=torch.bfloat16):
                    logits = model(features_padded, bag_sizes)  # [batch_size, num_classes]
                    loss = criterion(logits, labels)
            else:
                # 标准FP32推理
                logits = model(features_padded, bag_sizes)  # [batch_size, num_classes]
                loss = criterion(logits, labels)
            
            total_loss += loss.item()
            
            # 多分类：获取所有类别的概率
            probs = torch.softmax(logits.float(), dim=1)  # 确保用float32计算softmax
            preds = torch.argmax(logits, dim=1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    # 多分类：all_probs需要拼接为[N, num_classes]的数组
    all_probs = np.vstack(all_probs) if all_probs else None
    
    metrics = calculate_metrics(
        np.array(all_labels),
        np.array(all_preds),
        all_probs
    )
    
    return avg_loss, metrics['bacc'], metrics['auc'], metrics['f1_weighted']


def train_single_run(train_features, train_labels, test_features, test_labels, config,
    input_dim, run, device, logger):
    """
    训练单次运行
    Args:
        train_features: 训练集特征
        train_labels: 训练集标签
        test_features: 测试集特征
        test_labels: 测试集标签
        config: 配置
        input_dim: 输入维度
        run: 当前运行次数
        device: 设备
        logger: 日志记录器
        
    Returns:
        metrics: 最后一次训练的指标
    """
    # 创建数据集和数据加载器
    train_dataset = MILDataset(train_features, train_labels)
    test_dataset = MILDataset(test_features, test_labels)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['mil']['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config['mil']['num_workers'],
        pin_memory=True  # 加速CPU到GPU传输
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['mil']['batch_size'],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config['mil']['num_workers'],
        pin_memory=True  # 加速CPU到GPU传输
    )
    
    # 创建模型
    model = build_mil_model(
        config,
        logger,
        input_dim=input_dim,
        num_classes=7,
    ).to(device)
    
    # 计算类别权重处理不平衡
    unique_classes, class_counts = np.unique(train_labels, return_counts=True)
    n_samples = len(train_labels)
    n_classes = len(unique_classes)
    weights = n_samples / (n_classes * class_counts)
    # print(weights)
    weight_tensor = torch.zeros(7).float().to(device)
    for myclass, weight in zip(unique_classes, weights):
        weight_tensor[int(myclass)] = weight
        
    # logger.info(f"Run {run+1} Class weights: {weight_tensor.cpu().tolist()}")
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['mil']['learning_rate'],
        weight_decay=config['mil']['weight_decay']
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['mil']['epochs'],
        eta_min=1e-6
    )
    
    # 混合精度训练设置
    use_amp = config['mil'].get('use_amp', True)  # 默认启用混合精度
    
    # 训练循环
    test_loss, test_bacc, test_auc, test_f1 = 0.0, 0.0, 0.0, 0.0
    
    pbar = tqdm(range(config['mil']['epochs']), desc=f"Run {run+1}")
    for epoch in pbar:
        train_loss, train_bacc, train_auc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device, use_amp
        )
        
        scheduler.step()
        
        pbar.set_postfix({
            'train_auc': f'{train_auc:.4f}',
            'train_bacc': f'{train_bacc:.4f}',
            'train_f1': f'{train_f1:.4f}',
            'train_loss': f'{train_loss:.4f}'
        })

        # if (epoch + 1) % 5 == 0 or epoch == 0:
            #  logger.info(f"  Epoch {epoch+1}/{config['mil']['epochs']} - Train Loss: {train_loss:.4f}, AUC: {train_auc:.4f}, BACC: {train_bacc:.4f}")
        
    # 训练完成后进行一次测试
    test_loss, test_bacc, test_auc, test_f1 = test(
        model, test_loader, criterion, device, use_amp
    )
    return {
        'test_loss': test_loss,
        'test_bacc': test_bacc,
        'test_auc': test_auc,
        'test_f1': test_f1,
        'epoch': config['mil']['epochs']
    }


def mil_multiple_runs(features_list, labels, config, input_dim, device, logger, sets=None):
    """
    使用多个随机种子运行MIL训练
    
    Args:
        features_list: 特征列表
        labels: 标签数组
        config: 配置
        input_dim: 输入维度
        device: 设备
        logger: 日志记录器
        sets: Set列表（可选），如果提供则按Set划分，否则随机划分
        
    Returns:
        包含平均指标和标准差的字典
    """
    n_runs = config['mil'].get('n_runs', 5)  # 默认运行5次
    base_seed = config['mil']['random_seed']
    
    all_bacc = []
    all_auc = []
    all_f1 = []
    
    # 根据Set列划分数据集
    # Training + Validation 作为训练集，Testing 作为测试集
    sets_array = np.array(sets)
    train_idx = np.where((sets_array == 'Training') | (sets_array == 'Validation'))[0]
    test_idx = np.where(sets_array == 'Testing')[0]
    
    logger.info(f"使用Set列划分数据集:")
    logger.info(f"  Training: {len(train_idx)} samples")
    logger.info(f"  Testing: {len(test_idx)} samples")
    
    train_features = [features_list[i] for i in train_idx]
    train_labels = labels[train_idx]
    test_features = [features_list[i] for i in test_idx]
    test_labels = labels[test_idx]
    
    # 打印数据集分布信息（多分类统计）
    logger.info("  Train分布:")
    for class_idx in range(7):
        count = np.sum(train_labels == class_idx)
        logger.info(f"    Class {class_idx}: {count} samples")
    
    logger.info("  Test分布:")
    for class_idx in range(7):
        count = np.sum(test_labels == class_idx)
        logger.info(f"    Class {class_idx}: {count} samples")
    
    for run in range(n_runs):
        seed = base_seed + run  # 每次运行使用不同的种子
        logger.info(f"\n--- Run {run + 1}/{n_runs} (seed={seed}) ---")
        
        # 设置当前run的随机种子
        set_seed(seed)
        
        # 训练
        metrics = train_single_run(
            train_features, train_labels,
            test_features, test_labels,
            config, input_dim, run, device, logger
        )
        
        all_bacc.append(metrics['test_bacc'])
        all_auc.append(metrics['test_auc'])
        all_f1.append(metrics['test_f1'])
        
        logger.info(f"  Run {run+1} - test_loss: {metrics['test_loss']:.4f}, test_bacc: {metrics['test_bacc']:.4f}, test_auc: {metrics['test_auc']:.4f}, test_f1: {metrics['test_f1']:.4f}")
    
    return {
        'test_bacc': np.mean(all_bacc),
        'test_bacc_std': np.std(all_bacc),
        'test_auc': np.mean(all_auc),
        'test_auc_std': np.std(all_auc),
        'test_f1': np.mean(all_f1),
        'test_f1_std': np.std(all_f1),
        'run_test_bacc': all_bacc,
        'run_test_auc': all_auc,
        'run_test_f1': all_f1
    }



def evaluate_mil(config_path="config.yaml"):
    """
    运行MIL评估
    Args:
        config_path: 配置文件路径
        
    Returns:
        评估结果字典
    """
    # 加载配置
    config = load_config(config_path)
    
    f_dir = config['data'].get('feature_dir')
    f_dim = config['data'].get('feature_dim')
    
    if not f_dir or not os.path.exists(f_dir):
        raise ValueError(f"特征目录不存在: {f_dir}")
    
    # 设置日志记录器
    results_dir = config['output']['results_dir']
    model_name = config['data']['model_name']
    logger = setup_logger(results_dir, name=f"mil_train_{model_name}")
    
    # 记录输入参数
    logger.info(f"开始MIL评估...")
    logger.info(f"配置文件: {config_path}")
    logger.info(f"模型名称: {model_name}")
    logger.info(f"评估目录: {f_dir}")
    logger.info(f"特征维度: {f_dim}")
    logger.info(f"Batch size: {config['mil']['batch_size']}")
    logger.info(f"Learning rate: {config['mil']['learning_rate']}")
    logger.info(f"Weight decay: {config['mil']['weight_decay']}")   
    logger.info(f"Random seed: {config['mil']['random_seed']}")
    logger.info(f"Epochs: {config['mil']['epochs']}")
    logger.info(f"Num workers: {config['mil']['num_workers']}")
    
    # 混合精度训练设置
    use_amp = config['mil'].get('use_amp', True)
    logger.info(f"混合精度训练(BF16): {'启用' if use_amp else '禁用'}")
    
    # 设置随机种子
    set_seed(config['mil']['random_seed'])
    
    # 设备
    device = torch.device(f'cuda:{config["mil"]["device"]}' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 加载标签和Set信息
    set_col = config['data'].get('set_col', 'Set')  # 默认使用'Set'列
    label_dict, set_dict = load_labels_from_csv(
        config['data']['label_csv'],
        config['data']['slide_id_col'],
        config['data']['label_col'],
        set_col=set_col
    )
    
    logger.info(f"加载了 {len(label_dict)} 个slide的标签")
    if set_dict:
        logger.info(f"加载了 {len(set_dict)} 个slide的Set信息")
    
    # 加载MIL数据集
    features_list, labels, slide_ids, sets = load_mil_dataset(f_dir, label_dict, set_dict)
    logger.info(f"加载了 {len(features_list)} 个slides")
    
    # 统计信息
    num_patches = [f.shape[0] for f in features_list]
    logger.info(f"Patch数量统计: min={min(num_patches)}, max={max(num_patches)}, mean={np.mean(num_patches):.1f}")
    
    # MIL多次运行
    logger.info("\n[MIL] Attention-based MIL")
    mil_results = mil_multiple_runs(
        features_list, labels, config, f_dim, device, logger, sets=sets
    )
    
    logger.info(f"\n最终结果:")
    logger.info(f"  BACC: {mil_results['test_bacc']:.4f} ± {mil_results['test_bacc_std']:.4f}")
    logger.info(f"  AUC:  {mil_results['test_auc']:.4f} ± {mil_results['test_auc_std']:.4f}")
    logger.info(f"  F1 (weighted): {mil_results['test_f1']:.4f} ± {mil_results['test_f1_std']:.4f}")
    
    return mil_results


def main():
    parser = argparse.ArgumentParser(description='MIL特征评估')
    parser.add_argument('--config', type=str, default='config.yaml',help='配置文件路径')
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 运行评估
    results = evaluate_mil(args.config)
    
    # 获取配置信息
    model_name = config['data']['model_name']
    final_results = {model_name: {'Attention MIL': results}}
    
    return final_results


if __name__ == "__main__":
    main()
