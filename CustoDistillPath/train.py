import sys
import argparse
import logging
import os
from pathlib import Path
from typing import Dict, Tuple
from datetime import datetime
import numpy as np

import torch
import torch.distributed as dist
import torch.optim as optim
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.amp import autocast
from tqdm import tqdm
from torchvision import transforms

from data import TCGAMetadataParser
from data.dataset import (
    create_phase1_dataloaders,
    create_phase2_dataloaders,
)
from models import (
    AdversarialModel,
    StudentModel,
)
from models.adversarial_model import GradientReversal
from losses import MultiLabelSupConLoss, Dino

from utils.helpers import (
    set_seed,
    get_device,
    load_config,
    save_checkpoint,
    EarlyStopping,
    AverageMeter,
    setup_distributed,
    cleanup_distributed,
)
from utils.metrics import regular_evaluation
import torch.nn.functional as F
from utils.helpers import load_checkpoint
from losses import DistillationLoss
from collections import Counter
from torchvision import transforms as T




def get_input_size_for_backbone(backbone: str) -> int:
    """
    根据 backbone 名称确定模型输入尺寸
    
    Args:
        backbone: 模型 backbone 名称
    
    Returns:
        input_size: 输入图像尺寸 (224 for ViT/TinyViT, 256 for ResNet)
    """
    backbone_lower = backbone.lower()
    
    # ViT 和 TinyViT 系列需要 224x224
    if 'vit' in backbone_lower or 'tinyvit' in backbone_lower or 'tiny_vit' in backbone_lower:
        return 224
    
    # ResNet 系列使用 256x256 (与原始 patch 尺寸一致)
    if 'resnet' in backbone_lower:
        return 256
    
    # 默认返回 256
    return 256



def setup_logging(config: dict, phase: int = None) -> logging.Logger:
    """
    设置日志系统
    Args: 
        config: 配置字典
        phase: 训练阶段(1或2),None表示完整流程
    Returns:
        logger: 配置好的logger对象
    用logger.info来替代print
    """
    # 创建日志目录
    log_dir = Path(config['logging']['log_dir'])
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成日志文件名
    timestamp = datetime.now().strftime(r'%Y%m%d_%H:%M:%S')
    if phase is not None:
        log_filename = f'phase{phase}_{timestamp}.log'
    else:
        log_filename = f'full_pipeline_{timestamp}.log'
    log_path = log_dir / log_filename
    
    # 配置日志格式
    log_format = r'%(asctime)s - %(levelname)s - %(message)s'
    date_format = r'%Y-%m-%d %H:%M:%S'
    
    # 创建logger
    logger = logging.getLogger('PathologyDistillation')
    logger.setLevel(logging.INFO)
    
    # 清除已有的handlers（避免重复）
    if logger.handlers:
        logger.handlers.clear()

    # 文件handler -----
    file_handler = logging.FileHandler(log_path, encoding='utf-8') 
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(log_format, date_format))
    
    # 控制台handler -----
    console_handler = logging.StreamHandler(sys.stdout) 
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    
    # 绑定与测试
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.info(f'日志文件已创建: {log_path}')
        logger.info('='*80)
    else:
        # 非主进程只输出错误信息
        logger.setLevel(logging.ERROR)
        logger.addHandler(console_handler)
    
    return logger


class Phase1Trainer:
    """
    第一阶段训练器
    使用监督对比学习(Supervised Contrastive Learning)预训练Adversarial Model
    支持可配置的多个监督信号进行多标签对比学习
    """
    def __init__(self, model: AdversarialModel, train_loader: DataLoader, val_loader: DataLoader, config: dict, device: torch.device, logger: logging.Logger = None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger = logger
        self.random_seed = config['training']['random_seed']

        # 获取任务配置
        phase1_config = config['training']['phase1']
        self.adversarial_tasks = phase1_config['adversarial_tasks']
        self.task_names = [task['name'] for task in self.adversarial_tasks]
        
        # 保存类别数量（用于评估指标计算）
        self.task_num_classes = model.task_num_classes

        # 训练配置
        self.epochs = phase1_config['epochs']
        self.lr = phase1_config['lr']
        self.weight_decay = phase1_config['weight_decay']
        
        # 从任务配置中提取损失权重
        label_weights = {task['name']: task['lambda_weight'] for task in self.adversarial_tasks}
        
        # 监督对比学习配置
        self.supcon_temperature = phase1_config['temperature']
        
        # CE损失权重（用于训练分类层）
        self.lambda_ce = phase1_config['lambda_ce']  # CE损失的权重
        
        # 监督对比学习损失函数（多标签）
        self.supcon_loss = MultiLabelSupConLoss(
            temperature=self.supcon_temperature,
            label_weights=label_weights
        )

        self.backbone_name = config['model']['adversarial']['backbone']
        self.timestamp = datetime.now().strftime(r'%Y%m%d_%H%M')


        sample_ratio = self.config['training']['phase1'].get('sample_ratio', 1.0)
        total_steps = len(self.train_loader)
        steps_per_epoch = int(total_steps * sample_ratio) if sample_ratio < 1.0 else total_steps
        self.logger.info("="*50)
        self.logger.info("第一阶段: 监督对比学习预训练Adversarial Model")
        self.logger.info(f"  - 混合精度训练: BF16")
        self.logger.info(f"  - backbone: {self.backbone_name}")
        self.logger.info(f"  - random seed: {self.random_seed}")
        self.logger.info(f"  - 温度参数: {self.supcon_temperature}")
        self.logger.info(f"  - 训练集大小: {len(self.train_loader.dataset)}")
        self.logger.info(f"  - 验证集大小: {len(self.val_loader.dataset)}")
        self.logger.info(f"  - Batch size: {self.train_loader.batch_size}")
        self.logger.info(f"  - Learning rate: {self.lr}")
        for task in self.adversarial_tasks:
            self.logger.info(f"  - lambda_{task['name']}: {task['lambda_weight']}")
        self.logger.info(f"  - lambda_ce: {self.lambda_ce}")
        self.logger.info(f"  - Weight decay: {self.weight_decay}")
        self.logger.info(f"  - 训练轮数: {self.epochs}")
        self.logger.info(f"  - 每个epoch训练数据采样比例: {sample_ratio*100:.1f}% ({steps_per_epoch}/{total_steps} steps/epoch)")
        
        # 计算类别权重（基于Slide分布，快速）
        self.class_weights = self._compute_class_weights()
        
        self.logger.info("="*50)

        # DDP 处理
        if dist.is_initialized():
            if self.logger: self.logger.info("配置 DDP (Phase 1)...")
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
            # 不指定 device_ids，让 DDP 自动从 CUDA_VISIBLE_DEVICES 和 LOCAL_RANK 获取
            self.model = DDP(self.model)

        # 优化器
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # 学习率调度器
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=1e-6)

        # 早停
        early_stop_config = config['training']['early_stopping']
        self.early_stopping = EarlyStopping(patience=early_stop_config['patience'],
            min_delta=early_stop_config['min_delta'],mode='max')
        # 保存路径
        self.checkpoint_dir = Path(config['logging']['checkpoint_dir']) / 'phase1'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        

        
        self.best_acc = 0.0
    
    def _compute_class_weights(self) -> Dict[str, torch.Tensor]:
        """
        基于Slide层级的分布快速计算类别权重
        Returns:
            {task_name: tensor([weight_class0, weight_class1, ...])} 
        """
        self.logger.info("\n" + "="*50)
        self.logger.info("计算类别权重 (基于Slide分布)")
        self.logger.info("="*50)
        
        class_weights_dict = {}
        dataset = self.train_loader.dataset
        
        # dataset.labels 是字典: {slide_id: (val_task0, val_task1, ...)}
        if not hasattr(dataset, 'labels'):
            self.logger.warning("Dataset缺少labels属性，无法计算权重，将使用默认权重。")
            return {}

        total_slides = len(dataset.labels)
        self.logger.info(f"用于计算权重的Slide总数: {total_slides}")

        # 遍历每个任务计算权重
        for task_idx, task_name in enumerate(self.task_names):
            # 快速提取该任务的所有Slide标签
            # 这里的 dataset.labels.values() 直接返回元组列表，速度极快
            task_labels = [labels_tuple[task_idx] for labels_tuple in dataset.labels.values()]
            
            # 统计分布
            counter = Counter(task_labels)
            num_classes = self.task_num_classes[task_name]
            
            # 计算权重：反比于Slide数量
            weights = []
            for class_id in range(num_classes):
                count = counter.get(class_id, 0)
                # 简单的平滑处理，避免除以0（虽然分层抽样后不应出现0）
                weights.append(1.0 / (count if count > 0 else 1.0))
            
            # 归一化：使平均权重为1
            weights = torch.tensor(weights, dtype=torch.float32)
            weights = weights / weights.sum() * num_classes
            weights = weights.to(self.device)
            
            class_weights_dict[task_name] = weights
            
            # 打印详细信息
            weights_list = [round(w, 3) for w in weights.cpu().tolist()]
            sorted_dist = dict(sorted(counter.items()))
            self.logger.info(f"\n任务: {task_name}")
            self.logger.info(f"  Slide分布: {sorted_dist}")
            self.logger.info(f"  计算权重: {weights_list}")
            
            # 计算样本-权重积，检查是否平衡
            # 理想情况下 count * weight 应该对每个类都大致相等
            balance_check = [round(counter.get(i,0) * weights[i].item(), 1) for i in range(num_classes)]
            self.logger.info(f"  平衡检查 (Slide数 * 权重): {balance_check} (应大致相等)")
        
        self.logger.info("\n" + "="*50)
        return class_weights_dict

    
    def _compute_supcon_loss(self,features: Dict[str, torch.Tensor],labels: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        return self.supcon_loss(features, labels)
    
    def _compute_ce_loss(self, logits: Dict[str, torch.Tensor],labels: Dict[str, torch.Tensor]) -> torch.Tensor:
        """计算加权交叉熵损失"""
        total_loss_ce = 0.0
        for task, task_logits in logits.items():
            task_labels = labels[task]
            # 获取对应的类别权重
            weight = self.class_weights.get(task, None)
            
            task_loss = F.cross_entropy(task_logits, task_labels, weight=weight)
            total_loss_ce = total_loss_ce + task_loss
        return total_loss_ce
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        
        # DDP下设置sampler epoch以保证shuffle正确
        if dist.is_initialized():
            self.train_loader.sampler.set_epoch(epoch)
            
        supcon_loss_meter = AverageMeter()
        ce_loss_meter = AverageMeter()
        total_loss_meter = AverageMeter()
        bacc_meter = AverageMeter()
        f1_meter = AverageMeter()

        # 计算每个epoch实际训练的步数
        sample_ratio = self.config['training']['phase1'].get('sample_ratio', 1.0)
        total_steps = len(self.train_loader)
        max_steps = int(total_steps * sample_ratio) if sample_ratio < 1.0 else total_steps
        
        pbar = tqdm(self.train_loader, desc=f'Phase1 Epoch {epoch+1}/{self.epochs}', 
                    total=max_steps,  # 设置进度条总长度
                    disable=not (not dist.is_initialized() or dist.get_rank() == 0))
        
        for step, batch in enumerate(pbar):
            # 达到指定步数后停止
            if step >= max_steps:
                break
            
            # 每10个step打印一次日志
            if step>0 and step % 100 == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
                 self.logger.info(f"Epoch: [{epoch+1}/{self.epochs}][{step}/{max_steps}] "
                                  f"Loss: {total_loss_meter.val:.4f} ({total_loss_meter.avg:.4f}) "
                                  f"SupCon: {supcon_loss_meter.val:.4f} ({supcon_loss_meter.avg:.4f}) "
                                  f"CE: {ce_loss_meter.val:.4f} ({ce_loss_meter.avg:.4f}) "
                                  f"BACC: {bacc_meter.val:.4f} ({bacc_meter.avg:.4f}) "
                                  f"F1: {f1_meter.val:.4f} ({f1_meter.avg:.4f})")
            
            # 处理批次数据（支持字典和元组两种格式）
            if isinstance(batch, dict):
                images = batch['image'].to(self.device)
                labels_dict = batch['labels']
                labels = {task_name: labels_dict[task_name].to(self.device) for task_name in self.task_names}
            else:
                # 元组格式：(image, *label_ids)
                images = batch[0].to(self.device)
                labels = {task_name: batch[i+1].to(self.device) for i, task_name in enumerate(self.task_names)}

            self.optimizer.zero_grad()
            
            # 使用BF16混合精度训练
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                # DDP 兼容处理
                # model_to_call = self.model.module if isinstance(self.model, DDP) else self.model
                # features, logits = model_to_call.get_features_and_logits(images)
                features, logits = self.model(images)

                # ===== 分支1: 监督对比学习损失 =====
                loss_supcon, _ = self._compute_supcon_loss(features, labels)
                # ===== 分支2: 交叉熵损失 =====
                loss_ce = self._compute_ce_loss(logits, labels)
                # print("testestes",features['center'].dtype) # test
                
                # 总损失
                total_loss = loss_supcon + self.lambda_ce * loss_ce
            
            with torch.inference_mode():
                batch_bacc_list = []
                batch_f1_list = []
                for task_name in self.task_names:
                    task_bacc, task_f1 = regular_evaluation(logits[task_name], labels[task_name], self.task_num_classes[task_name])
                    batch_bacc_list.append(task_bacc)
                    batch_f1_list.append(task_f1)
                batch_bacc_avg = np.mean(batch_bacc_list)
                batch_f1_avg = np.mean(batch_f1_list)

            total_loss.backward()
            self.optimizer.step()
            
            # 更新meters
            batch_size = images.size(0)
            supcon_loss_meter.update(loss_supcon.item(), batch_size)
            ce_loss_meter.update(loss_ce.item(), batch_size)
            total_loss_meter.update(total_loss.item(), batch_size)
            bacc_meter.update(batch_bacc_avg, batch_size)
            f1_meter.update(batch_f1_avg, batch_size)
            
            pbar.set_postfix({ # 当前累计平均指标
                'supcon_loss': f'{supcon_loss_meter.avg:.4f}',
                'ce_loss': f'{ce_loss_meter.avg:.4f}',
                'total_loss': f'{total_loss_meter.avg:.4f}',
                'bacc_avg': f'{bacc_meter.avg:.4f}',
                'f1_avg': f'{f1_meter.avg:.4f}',
            })
        metrics = { # epoch 平均
            'loss': total_loss_meter.avg,
            'supcon_loss': supcon_loss_meter.avg,
            'ce_loss': ce_loss_meter.avg,
            'bacc_avg': bacc_meter.avg,
            'f1_avg': f1_meter.avg,
        }
        
        return metrics
    
    @torch.inference_mode()
    def validate(self) -> Dict[str, float]:
        """验证（计算SupCon Loss和分类准确率）"""
        self.model.eval()
        
        # 损失记录
        supcon_loss_meter = AverageMeter()
        ce_loss_meter = AverageMeter()
        
        # 收集预测和标签
        all_logits = {task: [] for task in self.task_names}
        all_labels = {task: [] for task in self.task_names}
        
        pbar = tqdm(self.val_loader, desc='Validating', disable=not (not dist.is_initialized() or dist.get_rank() == 0))
        for batch in pbar:
            # 处理批次数据（支持字典和元组两种格式）
            if isinstance(batch, dict):
                images = batch['image'].to(self.device)
                labels_dict = batch['labels']
                labels = {task_name: labels_dict[task_name].to(self.device) for task_name in self.task_names}
            else:
                # 元组格式：(image, *label_ids)
                images = batch[0].to(self.device)
                labels = {task_name: batch[i+1].to(self.device) for i, task_name in enumerate(self.task_names)}
            
            # features_supcon, logits = model.get_features_and_logits(images)
            features_supcon, logits = self.model(images)
            loss_supcon, _ = self._compute_supcon_loss(features_supcon, labels)
            loss_ce = self._compute_ce_loss(logits, labels)
            
            supcon_loss_meter.update(loss_supcon.item(), images.size(0))
            ce_loss_meter.update(loss_ce.item(), images.size(0))
            
            # 收集预测结果
            for task_name in self.task_names:
                all_logits[task_name].append(logits[task_name].cpu().numpy())
                all_labels[task_name].append(labels[task_name].cpu().numpy())
        
        # --- 本地计算指标 ---
        metrics = {
            'loss': supcon_loss_meter.avg,
            'supcon_loss': supcon_loss_meter.avg,
            'ce_loss': ce_loss_meter.avg,
        }
        
        bacc_list, f1_list = [], []
        for task_name in self.task_names:
            task_logits = np.concatenate(all_logits[task_name], axis=0) if all_logits[task_name] else np.array([])
            task_labels = np.concatenate(all_labels[task_name], axis=0) if all_labels[task_name] else np.array([])
            
            if len(task_labels) > 0:
                bacc, macro_f1 = regular_evaluation(task_logits, task_labels, self.task_num_classes[task_name])
            else:
                bacc, macro_f1 = 0.0, 0.0

            metrics[f'{task_name}_bacc'] = bacc
            metrics[f'{task_name}_f1'] = macro_f1
            bacc_list.append(bacc)
            f1_list.append(macro_f1)
        
        metrics['avg_bacc'] = np.mean(bacc_list)
        metrics['avg_f1'] = np.mean(f1_list)
        
        # --- DDP 指标同步 ---
        if dist.is_initialized():
            keys_to_sync = ['loss', 'supcon_loss', 'ce_loss', 'avg_bacc', 'avg_f1']
            tensor_to_sync = torch.tensor([metrics[k] for k in keys_to_sync], device=self.device)
            dist.all_reduce(tensor_to_sync, op=dist.ReduceOp.SUM)
            tensor_to_sync /= dist.get_world_size()
            
            for i, k in enumerate(keys_to_sync):
                metrics[k] = tensor_to_sync[i].item()
        
        return metrics
    
    def train(self) -> str:
        """完整训练流程"""

        for epoch in range(self.epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            
            self.scheduler.step()
            
            log_msg = f"\nEpoch: {epoch+1}/{self.epochs}\n"
            log_msg += f"  Train - Total Loss: {train_metrics['loss']:.4f}, SupCon: {train_metrics['supcon_loss']:.4f}, CE: {train_metrics['ce_loss']:.4f}\n"
            log_msg += f"  Val   - Total Loss: {val_metrics['loss']:.4f}, SupCon: {val_metrics['supcon_loss']:.4f}, CE: {val_metrics['ce_loss']:.4f}\n"
            for task_name in self.task_names:
                log_msg += f"          {task_name.capitalize():12s} - BACC: {val_metrics[f'{task_name}_bacc']:.4f}, F1: {val_metrics[f'{task_name}_f1']:.4f}\n"
            log_msg += f"          Average   - BACC: {val_metrics['avg_bacc']:.4f}, F1: {val_metrics['avg_f1']:.4f}"
            # 只有 Rank 0 负责打印和保存
            if not dist.is_initialized() or dist.get_rank() == 0:
                self.logger.info(log_msg)
                
                # 保存最佳模型（基于平均balanced accuracy）
                avg_bacc = val_metrics['avg_bacc']
                if avg_bacc > self.best_acc:
                    self.best_acc = avg_bacc
                    checkpoint_path = str(self.checkpoint_dir / f'best_adversarial_model_{self.backbone_name}_tasknum_{len(self.adversarial_tasks)}_{self.timestamp}.pth')
                    save_checkpoint(
                        model=self.model.module if isinstance(self.model, DDP) else self.model,
                        optimizer=self.optimizer,
                        epoch=epoch,
                        loss=val_metrics['loss'],
                        save_path=checkpoint_path,
                        bacc=self.best_acc,
                        f1=val_metrics['avg_f1'],
                    )
                    self.logger.info(f"保存最佳模型 (avg_bacc={self.best_acc:.4f}) -> {checkpoint_path}")
            
            # 用 avg_bacc 早停
            if self.early_stopping(val_metrics['avg_bacc']):
                if not dist.is_initialized() or dist.get_rank() == 0:
                    self.logger.info(f"\n早停触发于epoch {epoch+1}")
                break
        
        final_checkpoint = str(self.checkpoint_dir / f'best_adversarial_model_{self.backbone_name}_tasknum_{len(self.adversarial_tasks)}_{self.timestamp}.pth')
        if not dist.is_initialized() or dist.get_rank() == 0:
            self.logger.info(f"\n第一阶段训练完成！最佳平均准确率: {self.best_acc:.4f}")
            self.logger.info(f"最佳模型保存路径: {final_checkpoint}")
        
        if dist.is_initialized():
            dist.barrier()
            
        return final_checkpoint



class Phase2Trainer:
    def __init__(self,student_model: StudentModel,adversarial_model: AdversarialModel,train_loader: DataLoader,
        val_loader: DataLoader,config: dict,device: torch.device, logger: logging.Logger = None):

        self.student = student_model.to(device)
        self.adversarial = adversarial_model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger = logger
        
        # 冻结Adversarial Model
        self.adversarial.freeze()
        
        # 训练配置
        phase2_config = config['training']['phase2']
        self.epochs = phase2_config['epochs']
        self.lr = phase2_config['lr']
        self.weight_decay = phase2_config['weight_decay']
        
        self.if_use_adv_loss = phase2_config['if_use_adv_loss']
        loss_weights = phase2_config['loss_weights']
        self.lambda_distill = loss_weights['distillation']
        self.lambda_adv = loss_weights['adversarial']
        self.lambda_ssl = loss_weights.get('ssl', 0.0)
        self.if_use_ssl_loss = phase2_config.get('if_use_ssl_loss', False)

        self.student_backbone_name = config['model']['student']['backbone']
        self.timestamp = datetime.now().strftime(r'%Y%m%d_%H%M')
        self.image_size = get_input_size_for_backbone(self.student_backbone_name)
        sample_ratio = self.config['training']['phase2']['sample_ratio']
        total_steps = len(self.train_loader)
        steps_per_epoch = int(total_steps * sample_ratio) if sample_ratio < 1.0 else total_steps
        logger.info("\n" + "="*50)
        logger.info("第二阶段: tiles级别蒸馏训练Student Model")
        logger.info("  - 混合精度训练: BF16")
        logger.info(f"  - 每个epoch训练数据采样比例: {sample_ratio*100:.1f}% ({steps_per_epoch}/{total_steps} steps/epoch)")
        logger.info("训练参数")
        logger.info(f"student_backbone: {self.student_backbone_name}")
        logger.info(f"selected loss: distal_loss:True  adv_loss:{self.if_use_adv_loss} ssl_loss:{self.if_use_ssl_loss}")
        logger.info(f"lambda_distill: {self.lambda_distill}, lambda_adv: {self.lambda_adv}, lambda_ssl: {self.lambda_ssl}")
        logger.info(f"lr: {self.lr}, weight_decay: {self.weight_decay}")
        logger.info(f"epochs: {self.epochs}")
        logger.info(f"batch_size: {phase2_config['batch_size']}")
        logger.info(f"num_workers: {phase2_config['num_workers']}")
        logger.info(f"warmup_epochs: {phase2_config['warmup_epochs']}")
        logger.info(f"adv_grl_alpha: {phase2_config['adv_grl_alpha']}")
        logger.info(f"sample_ratio: {phase2_config['sample_ratio']}")
        logger.info(f"loss_weights: {loss_weights}")
        logger.info(f"if_add_data_aug: {phase2_config['if_add_data_aug']}")
        logger.info("="*50 + "\n")

        # 2. 其他损失函数
        self.distillation_loss = DistillationLoss(loss_type='mse', normalize=False)
        self.adv_distillation_loss = DistillationLoss(loss_type='cosine', normalize=True)
        
        # 3. 梯度反转层
        adv_grl_alpha = phase2_config['adv_grl_alpha']
        self.adv_grl = GradientReversal(alpha=adv_grl_alpha).to(device)
        
        # 4. DDP 处理
        if dist.is_initialized():
            self.logger.info("配置 DDP (Phase 2)...")
            self.student = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.student)
            # 设置find_unused_parameters=True，因为当不使用SSL时，ssl_proj不会被使用
            is_find_unused_parameters = not self.if_use_ssl_loss
            self.student = DDP(self.student, find_unused_parameters=is_find_unused_parameters)


        # 5. 优化器 (包含 Student Model)
        trainable_params = list(self.student.parameters())

        self.optimizer = optim.AdamW(
            trainable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        
        warmup_epochs = phase2_config['warmup_epochs']
        self.scheduler = self._create_scheduler(warmup_epochs)
        
        early_stop_config = config['training']['early_stopping']
        self.early_stopping = EarlyStopping(
            patience=early_stop_config['patience'],
            min_delta=early_stop_config['min_delta'],
            mode='min'
        )
        
        self.checkpoint_dir = Path(config['logging']['checkpoint_dir']) / 'phase2'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.best_loss = float('inf')

        if self.if_use_ssl_loss:
            self.local_crop = T.RandomResizedCrop((self.image_size, self.image_size), scale = (0.2, 0.4))
            self.global_crop = T.RandomResizedCrop((self.image_size, self.image_size), scale = (0.5, 1.))
            self.dino_loss = Dino(net = self.student,).to(device)
    
    def _create_scheduler(self, warmup_epochs: int):
        """创建带warmup的调度器"""
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / (self.epochs - warmup_epochs)
                return 0.5 * (1 + np.cos(np.pi * progress))
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def _process_batch(self, batch: Dict, is_training: bool = True) -> Dict[str, torch.Tensor]:
        """
        处理一个tiles batch的前向传播
        """
        patch = batch['patch'].to(self.device)  # (B, 3, H, W)
        teacher_feats = batch['teacher_features'].to(self.device) # (B, D)
        
        # 必须用到数据增强才能用DINO
        if self.if_use_ssl_loss and is_training and 'patch_aug' not in batch:
            raise ValueError("必须用到数据增强才能用DINO")

        local_image_one, local_image_two = None, None
        global_image_one, global_image_two = None, None

        if 'patch_aug' in batch:
            patch_aug = batch['patch_aug'].to(self.device)
            # 拼接输入：[Original, Augmented]
            patches_all = torch.cat([patch, patch_aug], dim=0) # (2*B, 3, H, W)
            # 复制 Teacher 标签：[Teacher, Teacher]
            teacher_feats_all = torch.cat([teacher_feats, teacher_feats], dim=0) # (2*B, D)

            if  self.if_use_ssl_loss:
                local_image_one, local_image_two   = self.local_crop(patch),  self.local_crop(patch_aug)
                global_image_one, global_image_two = self.global_crop(patch), self.global_crop(patch_aug)
        else:
            patches_all = patch
            teacher_feats_all = teacher_feats

        student_feats, features_adv, features_ssl_one, features_ssl_two = self.student(patches_all,local_image_one,local_image_two) # (B*V, D)

        # 1.
        loss_distill = self.distillation_loss(student_feats, teacher_feats_all)
        
        # 2.
        if self.if_use_adv_loss:
            student_feats_adv = self.adv_grl(features_adv)
            
            with torch.no_grad():
                # Adversarial Target 始终只提取原图 (patch) 的特征
                adv_target_orig = self.adversarial.backbone(patch) 
            
                if 'patch_aug' in batch:
                    # 如果有增强视图，则复制原图目标特征
                    adv_target_all = torch.cat([adv_target_orig, adv_target_orig], dim=0)
                else:
                    adv_target_all = adv_target_orig

            loss_adv = self.adv_distillation_loss(student_feats_adv, adv_target_all)
        else:
            # 不使用对抗损失时，用虚拟损失避免 DDP 错误
            loss_adv = (features_adv * 0.0).sum()
        
        # 3.
        if self.if_use_ssl_loss:
            # 根据is_training决定是否更新centers
            loss_ssl = self.dino_loss(features_ssl_one, features_ssl_two, global_image_one, global_image_two, update_centers=is_training)
        else:
            loss_ssl = (features_ssl_one * 0.0).sum() + (features_ssl_two * 0.0).sum()


        return {
            'distill': loss_distill,
            'adv': loss_adv,
            'ssl': loss_ssl,
        }
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.student.train()
        # 确保DINO的teacher始终保持eval模式（Dino.train()会强制teacher.eval()）
        if self.if_use_ssl_loss:
            self.dino_loss.train() 
        
        # DDP下设置sampler epoch
        if dist.is_initialized():
            self.train_loader.sampler.set_epoch(epoch)
        
        loss_meters = {
            'total': AverageMeter(),
            'distill': AverageMeter(),
            'adv': AverageMeter(),
            'ssl': AverageMeter(),
        }
        
        # 计算每个epoch实际训练的步数
        sample_ratio = self.config['training']['phase2']['sample_ratio']
        total_steps = len(self.train_loader)
        max_steps = int(total_steps * sample_ratio) if sample_ratio < 1.0 else total_steps
        # 仅主进程显示进度条
        pbar = tqdm(self.train_loader, desc=f'Phase2 Epoch {epoch+1}/{self.epochs}', 
                    total=max_steps,  # 设置进度条总长度
                    disable=not (not dist.is_initialized() or dist.get_rank() == 0))
        
        for step, batch in enumerate(pbar):
            # 达到指定步数后停止
            if step >= max_steps:
                break

            # 每50个step打印一次日志
            if step>0 and step % 50 == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
                 self.logger.info(f"Epoch: [{epoch+1}/{self.epochs}][{step}/{max_steps}] "
                                  f"Loss: {loss_meters['total'].val:.4f} ({loss_meters['total'].avg:.4f}) "
                                  f"Distill: {loss_meters['distill'].val:.4f} ({loss_meters['distill'].avg:.4f}) "
                                  f"Adv: {loss_meters['adv'].val:.4f} ({loss_meters['adv'].avg:.4f}) "
                                  f"SSl: {loss_meters['ssl'].val:.4f} ({loss_meters['ssl'].avg:.4f}) ")
            self.optimizer.zero_grad()
            
            # 使用BF16混合精度训练
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                losses = self._process_batch(batch, is_training=True)
                total_loss = (
                    self.lambda_distill * losses['distill'] +
                    self.lambda_adv * losses['adv'] +
                    self.lambda_ssl * losses['ssl']
                )
            
            total_loss.backward()
            self.optimizer.step()

            # 只有在使用SSL loss时才更新DINO的EMA
            if self.if_use_ssl_loss:
                # 更新teacher的EMA（由于Student在各卡已同步，Teacher会自动保持一致，无需手动通信）
                self.dino_loss.update_moving_average()
                
            bs = batch['patch'].size(0)
            loss_meters['total'].update(total_loss.item(), bs)
            loss_meters['distill'].update(losses['distill'].item(), bs)
            loss_meters['adv'].update(losses['adv'].item(), bs)
            loss_meters['ssl'].update(losses['ssl'].item(), bs)
            pbar.set_postfix({
                'loss': f'{loss_meters["total"].avg:.4f}',
                'distill': f'{loss_meters["distill"].avg:.4f}',
                'adv': f'{loss_meters["adv"].avg:.4f}',
                'ssl': f'{loss_meters["ssl"].avg:.4f}',
            })
        return {k: v.avg for k, v in loss_meters.items()} # 取当前epoch的平均值
    
    @torch.inference_mode()
    def validate(self) -> Dict[str, float]:
        self.student.eval()
        self.adversarial.eval()
        # 确保DINO的teacher始终保持eval模式
        if self.if_use_ssl_loss:
            self.dino_loss.eval()  
        loss_meters = {
            'total': AverageMeter(),
            'distill': AverageMeter(),
            'adv': AverageMeter(),
            'ssl': AverageMeter(),
        }
        
        pbar = tqdm(self.val_loader, desc='Validating', disable=not (not dist.is_initialized() or dist.get_rank() == 0))
        for batch in pbar:
            # 使用BF16混合精度验证，与训练时保持一致
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                losses = self._process_batch(batch, is_training=False)
                total_loss = (
                    self.lambda_distill * losses['distill'] +
                    self.lambda_adv * losses['adv'] +
                    self.lambda_ssl * losses['ssl']
                )
            
            bs = batch['patch'].size(0)
            loss_meters['total'].update(total_loss.item(), bs)
            loss_meters['distill'].update(losses['distill'].item(), bs)
            loss_meters['adv'].update(losses['adv'].item(), bs)
            loss_meters['ssl'].update(losses['ssl'].item(), bs)
        metrics = {k: v.avg for k, v in loss_meters.items()} # 取当前epoch的平均值
        
        # --- DDP 指标同步 ---
        if dist.is_initialized():
            keys = list(metrics.keys())
            tensor_to_sync = torch.tensor([metrics[k] for k in keys], device=self.device)
            dist.all_reduce(tensor_to_sync, op=dist.ReduceOp.SUM)
            tensor_to_sync /= dist.get_world_size()
            for i, k in enumerate(keys):
                metrics[k] = tensor_to_sync[i].item()
        return metrics
    
    def train(self) -> str:
        """完整训练流程"""
        best_epoch = 0
        for epoch in range(self.epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            
            self.scheduler.step()
            
            if not dist.is_initialized() or dist.get_rank() == 0: # 仅主进程打印日志
                self.logger.info(f"\nEpoch {epoch+1}/{self.epochs}")
                self.logger.info(f"  Train - Total: {train_metrics['total']:.4f}, "
                      f"Distill: {train_metrics['distill']:.4f}, "
                      f"Adv: {train_metrics['adv']:.4f}, "
                      f"SSl: {train_metrics['ssl']:.4f}")
                self.logger.info(f"  Val   - Total: {val_metrics['total']:.4f}, "
                      f"Distill: {val_metrics['distill']:.4f}, "
                      f"Adv: {val_metrics['adv']:.4f}, "
                      f"SSl: {val_metrics['ssl']:.4f}")
            
                # 使用蒸馏损失作为保存最佳模型的标准（因为对抗损失会持续增长）
                if val_metrics['distill'] < self.best_loss: 
                    self.best_loss = val_metrics['distill']
                    best_epoch = epoch
                    # 保存Student Model
                    student_to_save = self.student.module if isinstance(self.student, DDP) else self.student
                    save_checkpoint(
                        model=student_to_save,
                        optimizer=self.optimizer,
                        epoch=epoch,
                        loss=val_metrics['distill'],  # 保存蒸馏损失而非总损失
                        save_path=str(self.checkpoint_dir / f'best_student_{self.student_backbone_name}_{self.timestamp}.pth'),
                    )
            
            # 使用蒸馏损失作为早停标准
            if self.early_stopping(val_metrics['distill']):
                if not dist.is_initialized() or dist.get_rank() == 0:
                    self.logger.info(f"\n早停触发于epoch {epoch+1}")
                break
        
        if not dist.is_initialized() or dist.get_rank() == 0:
            self.logger.info(f"\n第二阶段训练完成！最佳验证蒸馏损失: {self.best_loss:.4f} epoch:{best_epoch+1}")
            self.logger.info(f"最佳模型保存路径: {str(self.checkpoint_dir / f'best_student_{self.student_backbone_name}_{self.timestamp}.pth')}")
        
        if dist.is_initialized():
            dist.barrier()
            
        return str(self.checkpoint_dir / f'best_student_{self.student_backbone_name}_{self.timestamp}.pth')



def train_full_pipeline(config: dict):
    """完整训练流程：阶段1 + 阶段2
    
    Args:
        config: 配置字典
    """
    # 设置日志
    logger = setup_logging(config, phase=None)
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info("="*80)
        logger.info("开始完整训练流程：Phase 1（预训练Adversarial Model）+ Phase 2（蒸馏Student Model）")
        logger.info("="*80)
    
    # ===== 阶段1：预训练Adversarial Model =====
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info("\n" + "="*50)
        logger.info("开始第一阶段训练...")
        logger.info("="*50)
    adversarial_checkpoint = train_phase1(config)
    
    # DDP同步：确保所有进程都完成阶段1
    if dist.is_initialized():
        dist.barrier()
    
    # ===== 阶段2：蒸馏训练Student Model =====
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info("\n" + "="*50)
        logger.info("开始第二阶段训练...")
        logger.info(f"使用Adversarial Model: {adversarial_checkpoint}")
        logger.info("="*50)
    student_checkpoint = train_phase2(config, adversarial_checkpoint)
    # 完成
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info("\n" + "="*80)
        logger.info("完整训练流程完成！")
        logger.info(f"  - Adversarial Model: {adversarial_checkpoint}")
        logger.info(f"  - Student Model: {student_checkpoint}")
        logger.info("="*80)
    
    return adversarial_checkpoint, student_checkpoint



def train_phase1(config: dict):
    """训练第一阶段"""
    logger = setup_logging(config, phase=1)
    
    set_seed(config['training']['random_seed'])
    
    if dist.is_initialized(): # 多卡训练
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
    else: # 单卡
        device = get_device(config['device'].get('gpu_ids', [0]))
    
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(f"当前设备: {device}")
    
    # 获取任务配置
    phase1_config = config['training']['phase1']
    adversarial_tasks = phase1_config['adversarial_tasks']
    # 加载元数据
    metadata_parser = TCGAMetadataParser(config['data']['metadata_path'], adversarial_tasks=adversarial_tasks)
    num_classes = metadata_parser.get_num_classes()

    logger.info(f"对抗训练任务和类别数:")
    for task_name, num_class in num_classes.items():
        logger.info(f"  - {task_name}: {num_class} 类")
    
    # ===== 第一阶段 =====
    logger.info("创建第一阶段数据集...")

    train_loader_p1, val_loader_p1 = create_phase1_dataloaders(
        patches_dir=config['data']['patches_img_dir'],
        metadata_path=config['data']['metadata_path'],
        adversarial_tasks=adversarial_tasks,
        batch_size=config['training']['phase1']['batch_size'],
        num_workers=config['training']['phase1']['num_workers'],
        train_proportion = config['training']['phase1']['train_proportion'],
        random_seed=config['training']['random_seed'],
    )
    
    adversarial_model = AdversarialModel(
        task_num_classes=num_classes,
        backbone=config['model']['adversarial']['backbone'],
        pretrained=config['model']['adversarial']['pretrained'],
    )
    
    phase1_trainer = Phase1Trainer(
        model=adversarial_model,
        train_loader=train_loader_p1,
        val_loader=val_loader_p1,
        config=config,
        device=device,
        logger=logger,
    )
    adversarial_checkpoint = phase1_trainer.train() # 训练 Adversarial Model
    return adversarial_checkpoint

def train_phase2(config: dict, adversarial_checkpoint: str):
    """训练第二阶段
    Args:
        config: 配置字典
        adversarial_checkpoint: 预训练的Adversarial Model路径
    """
    # 设置日志
    logger = setup_logging(config, phase=2)
    
    set_seed(config['training']['random_seed'])
    
    if dist.is_initialized():  # 多卡训练
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
    else:  # 单卡
        device = get_device(config['device'].get('gpu_ids', [0]))
    
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(f"当前设备: {device}")
    
    # ===== 第二阶段：tiles级别蒸馏 =====
    logger.info("创建第二阶段数据集...")
    
    # 根据学生模型 backbone 确定输入尺寸
    student_backbone = config['model']['student']['backbone']
    input_size = get_input_size_for_backbone(student_backbone)
    
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(f"学生模型: {student_backbone}")
        logger.info(f"自动确定输入尺寸: {input_size}x{input_size}")
    
    # 创建Phase2数据加载器
    train_loader_p2, val_loader_p2 = create_phase2_dataloaders(
        patches_dir=config['data']['patches_img_dir'],
        features_dir=config['data']['fm_features_dir'],
        batch_size=config['training']['phase2']['batch_size'],
        num_workers=config['training']['phase2']['num_workers'],
        train_proportion=config['training']['phase2']['train_proportion'],
        random_seed=config['training']['random_seed'],
        preload=config['training']['phase2']['preload_features'],
        compressed_dim=config['features']['compressed_dim'],
        if_use_data_aug=config['training']['phase2'].get('if_add_data_aug',False),
        input_size=input_size,  # 传入自动确定的输入尺寸
        model_names=config['models']['foundation_models']  # 从配置文件读取foundation models列表
    )
    
    # 获取任务配置
    phase1_config = config['training']['phase1']
    adversarial_tasks = phase1_config['adversarial_tasks']
    # 加载预训练的Adversarial Model
    metadata_parser = TCGAMetadataParser(config['data']['metadata_path'], adversarial_tasks=adversarial_tasks)
    num_classes = metadata_parser.get_num_classes()
    adversarial_model = AdversarialModel(
        task_num_classes=num_classes,
        backbone=config['model']['adversarial']['backbone'],
        pretrained=False,  # 从checkpoint加载权重
    )
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(f"加载预训练的Adversarial Model: {adversarial_checkpoint}")
    _, _, checkpoint = load_checkpoint(adversarial_checkpoint, adversarial_model, device=device)
    adversarial_model = adversarial_model.to(device)
    
    # 创建Student Model
    student_model = StudentModel(
        backbone=config['model']['student']['backbone'],
        pretrained=config['model']['student']['pretrained'],
        teacher_dim=config['features']['compressed_dim'] * len(config['models']['foundation_models']),
        adv_model_dim=adversarial_model.backbone_dim
    )
    
    # 创建Phase2训练器
    phase2_trainer = Phase2Trainer(
        student_model=student_model,
        adversarial_model=adversarial_model,
        train_loader=train_loader_p2,
        val_loader=val_loader_p2,
        config=config,
        device=device,
        logger=logger,
    )
    
    # 训练Student Model
    student_checkpoint = phase2_trainer.train()
    
    return student_checkpoint



def main():
    # 分布式环境初始化
    is_distributed, rank, gpu = setup_distributed()
    
    parser = argparse.ArgumentParser(description='病理图像蒸馏学习训练')
    parser.add_argument('--config', type=str, default='configs/config.yaml',help='配置文件路径')
    parser.add_argument('--phase', type=int, choices=[1, 2], default=None,help='只运行指定阶段')
    parser.add_argument('--adversarial_checkpoint', type=str, default=None,help='预训练的Adversarial Model路径')

    # torchrun --nproc_per_node=4 train.py  不需要手动传递这个参数
    parser.add_argument("--local_rank", type=int, default=0, help="Local rank")

    args = parser.parse_args()
    
    config = load_config(args.config)
    
    # 设置日志（如果不是单独阶段训练，则在此设置）
    if args.phase is None:
        logger = setup_logging(config, phase=None)
        if rank == 0:
            logger.info("开始完整训练流程（Phase 1 + Phase 2）")
            if is_distributed:
                logger.info("DDP 分布式训练已启用")
    
    if args.phase == 2 and args.adversarial_checkpoint is None:
        if rank == 0:
            raise ValueError("运行第二阶段需要提供 --adversarial_checkpoint")
        return 
    
    try:
        if args.phase is None:
            train_full_pipeline(config)
        elif args.phase == 1:
            train_phase1(config)
        elif args.phase == 2:
            train_phase2(config, args.adversarial_checkpoint)
    finally:
        # 清理分布式环境
        cleanup_distributed()


if __name__ == '__main__':
    main()