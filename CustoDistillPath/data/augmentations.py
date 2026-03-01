"""
病理图像数据增强模块 
"""
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms
import random
import io
import staintools
from torchvision.transforms import InterpolationMode

# ===================== 真实世界噪声=====================
# 染色噪声+光照噪声
class FastRandomStainAug: # PIL -> PIL
    def __init__(self, scale=0.15, prob=0.7):
        self.scale = scale
        self.prob = prob
        # 预先定义 ColorJitter，减少初始化开销
        self.color_jitter = transforms.ColorJitter(brightness=scale, contrast=scale)

    def __call__(self, img_pil):
        if random.random() > self.prob:
            return img_pil
        
        # 1. 直接对 PIL 进行亮度/对比度抖动
        img_pil = self.color_jitter(img_pil)
        # 2. Lab 空间扰动 (转为 numpy 处理)
        img_np = np.array(img_pil)
        img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB).astype(np.float32)
        # 向量化随机缩放
        scales = np.random.uniform(1 - self.scale, 1 + self.scale, 2)
        img_lab[:, :, 1] *= scales[0] # a
        img_lab[:, :, 2] *= scales[1] # b
        
        img_lab = np.clip(img_lab, 0, 255).astype(np.uint8)
        return Image.fromarray(cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB))

class JPEGCompression: # PIL->PIL
    # 压缩伪影，模拟 JPEG 压缩带来的块效应
    def __init__(self, quality_range=(60, 90), prob=0.5):
        """
        Args:
            quality_range: JPEG 质量范围（弱增强用 60-90）
            prob: 应用概率
        """
        self.quality_range = quality_range
        self.prob = prob
    
    def __call__(self, img):
        if random.random() > self.prob:
            return img
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        # 随机 JPEG 质量压缩
        quality = random.randint(*self.quality_range)
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer)


class GaussianNoise: # numpy->numpy
    # 扫描噪声，模拟扫描仪的电子噪声
    def __init__(self, sigma_range=(2,6), prob=0.3):
        """
        Args:
            sigma_range: 噪声标准差范围（8-bit 图像）
            prob: 应用概率
        """
        self.sigma_range = sigma_range
        self.prob = prob
    
    def __call__(self, img):
        if random.random() > self.prob:
            return img
        
        if isinstance(img, Image.Image):
            img = np.array(img)
        sigma = random.uniform(*self.sigma_range) 
        # print("sigma",sigma)
        noise = np.random.normal(0, sigma, img.shape)
        # print("testestest",img.astype(np.float32),noise)
        noisy = img.astype(np.float32) + noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        return noisy


# ===================== 集成增强管线 =====================
class Phase2Augmentation:
    """
    第二阶段训练增强
    病理特定增强 + 几何变换 + 颜色增强
    """
    def __init__(self, patch_size: int = 256, input_size: int = 256):
        """
        Args:
            patch_size: 原始patch尺寸（用于兼容性，目前未使用）
            input_size: 模型输入尺寸（ResNet: 256, ViT/TinyViT: 224）
        """
        self.input_size = input_size
        # 几何增强
        self.geometric_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ])
        # Resize transform（如果需要调整尺寸）
        self.resize_transform = transforms.Resize(size=(input_size, input_size)) if input_size != 256 else None
        
        # 真实噪声增强（保留原有的病理特定增强）
        self.stain_jitter = FastRandomStainAug(scale=0.1, prob=0.5)

        self.jpeg_compression = JPEGCompression(quality_range=(60, 90), prob=0.5)
        self.gaussian_noise = GaussianNoise(sigma_range=(1,2), prob=0.5)

        # 最终转换为tensor并归一化
        self.final_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def __call__(self, img):
        # PIL Image 或 numpy array 输入（单张）- 完整增强流程
        img = self.geometric_transforms(img) # PIL
        if self.resize_transform is not None:
            img = self.resize_transform(img) # Resize to target size if needed
        img = self.stain_jitter(img) # PIL
        img = self.jpeg_compression(img) # PIL
        img = self.gaussian_noise(img) # numpy
        
        return self.final_transforms(img)

class Phase2BaseAugmentation:
    """
    """
    def __init__(self, patch_size: int = 256, input_size: int = 256):
        """
        Args:
            patch_size: 原始patch尺寸（用于兼容性，目前未使用）
            input_size: 模型输入尺寸（ResNet: 256, ViT/TinyViT: 224）
        """
        self.input_size = input_size
        self.transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.Resize(size=(input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=torch.tensor([0.485, 0.456, 0.406]),
                std=torch.tensor([0.229, 0.224, 0.225])
            )
        ])
    
    def __call__(self, img):
        """
        Args:
            img: PIL Image 或 torch.Tensor batch (B, C, H, W), 值域[0,1]
        Returns:
            torch.Tensor (归一化后的 batch)
        """
        return self.transforms(img)

# ==================================
def get_transform_phase1():
    '''
    data transform with only image normalization  用于推理（验证集/测试集）   
    '''
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    transform_augs = transforms.Compose([
        transforms.Resize(size=(256, 256)),
        transforms.ToTensor(),
        normalize
        ])
    return transform_augs

def get_data_arg_transform_phase1():
    '''
    Phase1: Adversarial Model训练增强
    '''
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    transform_augs = transforms.Compose([
        # 几何变换
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.Resize(size=(256, 256)),
        transforms.ToTensor(),
        normalize
    ])
    return transform_augs
# ==================================


def get_train_transforms_phase2(input_size: int = 256):
    """
    Phase2 训练增强（带数据增强）
    Args:
        input_size: 模型输入尺寸 (ResNet: 256, ViT/TinyViT: 224)
    """
    return Phase2Augmentation(input_size=input_size)

def get_train_transforms_phase2_base(input_size: int = 256):
    """
    Phase2 训练基础增强（仅几何变换）
    Args:
        input_size: 模型输入尺寸 (ResNet: 256, ViT/TinyViT: 224)
    """
    return Phase2BaseAugmentation(input_size=input_size)

def get_val_transform_phase2(input_size: int = 256):
    '''
    data transform with only image normalization  用于推理（验证集/测试集）
    Args:
        input_size: 模型输入尺寸 (ResNet: 256, ViT/TinyViT: 224)
    '''
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    transform_augs = transforms.Compose([
        transforms.Resize(size=(input_size, input_size)),
        transforms.ToTensor(),
        normalize
        ])
    return transform_augs