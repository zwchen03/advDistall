"""
工具辅助函数
"""
import torch.distributed as dist
import os
import random
import numpy as np
import torch
import yaml
import logging
from omegaconf import OmegaConf

# 获取logger
logger = logging.getLogger('PathologyDistillation')


# 当使用torchrun运行代码，此时环境变量中会有 RANK 和 WORLD_SIZE
def setup_distributed():
    """初始化分布式训练环境"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"]) # 当前进程的rank
        world_size = int(os.environ["WORLD_SIZE"]) # 总进程数
        gpu = int(os.environ["LOCAL_RANK"]) # 当前进程的GPU编号
        
        torch.cuda.set_device(gpu) # 绑定当前进程到指定GPU
        dist.init_process_group(
            backend="nccl", 
            init_method="env://", 
            world_size=world_size, 
            rank=rank
        )
        # 显式指定 device_ids 以消除警告
        dist.barrier(device_ids=[gpu]) 
        logger.info(f"Distributed init: Rank {rank}/{world_size}, GPU {gpu}")
        return True, rank, gpu
    return False, 0, 0 # 如果没有RANK和WORLD_SIZE，则不是分布式训练

def cleanup_distributed():
    """清理分布式训练环境"""
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process():
    """判断是否为主进程"""
    return not dist.is_initialized() or dist.get_rank() == 0

def set_seed(seed: int = 42):
    """设置随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(gpu_ids: list = None):
    """获取计算设备"""
    if gpu_ids is None:
        gpu_ids = [0]
    
    if torch.cuda.is_available() and len(gpu_ids) > 0:
        device = torch.device(f"cuda:{gpu_ids[0]}")
        logger.info(f"使用GPU: {torch.cuda.get_device_name(gpu_ids[0])}")
    else:
        device = torch.device("cpu")
        logger.info("使用CPU")
    
    return device


def load_config(config_path: str):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return OmegaConf.create(config)


"""保存检查点"""
def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    save_path: str,
    scheduler=None,
    bacc: float = None,
    f1: float = None,
    **kwargs
):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'bacc': bacc,
        'f1': f1,
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    # 添加额外的参数
    checkpoint.update(kwargs)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(checkpoint, save_path)
    logger.info(f"检查点已保存到: {save_path}")


"""加载检查点"""
def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer = None,
    scheduler=None,
    device: torch.device = None
):
    if device is None:
        device = torch.device('cpu')
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', float('inf'))
    
    logger.info(f"检查点已从 {checkpoint_path} 加载, epoch: {epoch}, loss: {loss:.4f}")
    
    return epoch, loss, checkpoint


"""早停机制"""
class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


"""计算和存储平均值和当前值"""
class AverageMeter:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
