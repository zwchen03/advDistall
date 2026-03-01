import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable, Union
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import random
import cv2
import openslide
from tqdm import tqdm

from .augmentations import get_transform_phase1,get_data_arg_transform_phase1 
from .augmentations import get_train_transforms_phase2,get_train_transforms_phase2_base,get_val_transform_phase2

from .metadata_parser import TCGAMetadataParser
import logging
import torch.distributed as dist


# 获取logger
logger = logging.getLogger('PathologyDistillation')

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def read_h5_coords(coords_path: str) -> Tuple[dict, np.ndarray]:
    """
    读取h5坐标文件
    Args:
        coords_path: h5坐标文件路径    
    Returns:
        (attrs, coords) - 属性字典和坐标数组
    """
    with h5py.File(coords_path, 'r') as f:
        attrs = dict(f['coords'].attrs)
        coords = f['coords'][:]
    return attrs, coords


class WSIPatchReader:
    """
    用法：
        >>> reader = WSIPatchReader(wsi_path, coords_path)
        >>> patch = reader[0]  # 读取第一个patch
        >>> for patch in reader:  # 迭代所有patch
        ...     process(patch)
    """
    def __init__(self,wsi_path: str,coords_path: str,transform: Optional[Callable] = None,pil: bool = False):
        """
        Args:
            wsi_path: WSI文件路径
            coords_path: h5坐标文件路径
            transform: 可选的图像变换
            pil: 是否返回PIL Image（默认返回numpy数组）
        """
        self.wsi_path = wsi_path
        self.coords_path = coords_path
        self.transform = transform
        self.pil = pil
        
        # 打开WSI
        self._closed = False
        self.slide = openslide.open_slide(wsi_path)
        
        # 读取坐标和属性
        self.attrs, self.coords = read_h5_coords(coords_path)
        
        # 解析属性
        self.level0_mag = int(self.attrs.get('level0_magnification', 40))
        self.target_mag = int(self.attrs.get('target_magnification', 20))
        self.target_patch_size = int(self.attrs.get('patch_size', 256))
        
        # 计算读取参数
        self._compute_read_params()
    
    def _compute_read_params(self):
        """计算最佳读取参数"""
        self.downsample = self.level0_mag / self.target_mag #  下采样率: 从level0到target
        self.patch_size_src = round(self.target_patch_size * self.downsample) # level 0下需要读取的大小
        self.level, self.level_downsample = self._get_best_level(self.downsample) # 找最佳层级
        self.patch_size_level = round(self.patch_size_src / self.level_downsample) # 在最佳层级下读取的大小
    
    def _get_best_level(self, downsample: float) -> Tuple[int, float]:
        """找到最接近目标下采样率的金字塔层级"""
        level_downsamples = self.slide.level_downsamples
        best_level = 0
        for level, level_ds in enumerate(level_downsamples):
            if level_ds <= downsample * 1.01:  # 允许1%误差
                best_level = level
            else:
                break
        return best_level, level_downsamples[best_level]
    
    def __len__(self) -> int:
        return len(self.coords)
    
    def __getitem__(self, index: int) -> Tuple[Union[np.ndarray, Image.Image], Tuple[int, int]]:
        """获取指定索引的patch"""
        if not 0 <= index < len(self):
            raise IndexError(f"Index {index} out of range [0, {len(self)})")
        
        x, y = self.coords[index]
        patch = self.read_patch(int(x), int(y))
        
        if self.transform is not None:
            patch = self.transform(patch)
        
        return patch
    
    def read_patch(self, x: int, y: int) -> Union[np.ndarray, Image.Image]:
        """读取单个patch"""
        # 从最佳层级读取
        patch = self.slide.read_region(
            (x, y),
            self.level,
            (self.patch_size_level, self.patch_size_level),
        ).convert('RGB')
        if not self.pil:
            patch = np.array(patch)
        # print(self.target_patch_size,self.patch_size_level)
        # 如果需要，缩放到目标大小
        if self.patch_size_level != self.target_patch_size:
            if self.pil:
                patch = patch.resize((self.target_patch_size, self.target_patch_size))
            else:
                patch = cv2.resize(patch, (self.target_patch_size, self.target_patch_size))[:, :, :3]
        return patch
    
    def read_random_patches(self, num_patches: int = 1000) -> List[Union[np.ndarray, Image.Image]]:
        """随机抽取多个patch"""
        patches = []
        num_patches = min(num_patches, len(self.coords))  # 防止超出范围
        idx = random.sample(range(len(self.coords)), num_patches)
        # print(idx)
        for i in idx:  # 直接遍历 idx
            x, y = self.coords[i]
            patch = self.read_patch(int(x), int(y))
            patches.append(patch)
        return patches

    def read_all_patches(self) -> List[Union[np.ndarray, Image.Image]]:
        """读取所有patch"""
        patches = []
        for x,y in self.coords:
            patch = self.read_patch(int(x), int(y))
            patches.append(patch)
        return patches

    def __iter__(self):
        """迭代器"""
        self._index = 0
        return self
    
    def __next__(self):
        if self._index >= len(self):
            raise StopIteration
        result = self[self._index]
        self._index += 1
        return result
    
    def close(self):
        """关闭WSI"""
        if getattr(self, "_closed", False):
            return
        if hasattr(self, "slide") and self.slide is not None:
            try:
                self.slide.close()
            except Exception:
                pass
        self.slide = None
        self._closed = True
    
    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
    
    def __repr__(self) -> str:
        return (f"WSIPatchReader(patches={len(self)}, "
                f"target={self.target_patch_size}px @ {self.target_mag}x, "
                f"read_level={self.level})")



class AdversarialTrainingDataset(Dataset):
    """
    阶段1: 对抗模型训练数据集
    从预先切好的jpg patches读取，使用可配置的监督信号
    - 只保留同时具有所有有效label的slide
    - 每个slide的patches已预先切好并保存为jpg格式
    - __getitem__ 返回 (image, *label_ids) 或字典格式（向后兼容）
    """
    def __init__(self,patches_dir: str,metadata_parser: TCGAMetadataParser,slide_ids: Optional[List[str]] = None,transform: Optional[Callable] = None,return_dict: bool = True):
        """
        Args:
            patches_dir: patch图片目录
            metadata_parser: 元数据解析器
            slide_ids: 指定使用的slide ID列表
            transform: 图像变换
            return_dict: 是否返回字典格式（True）或元组格式（False）
        """
        self.patches_dir = Path(patches_dir)
        self.metadata_parser = metadata_parser
        self.slide_ids = slide_ids
        self.transform = transform
        self.return_dict = return_dict
        
        # 获取任务名称列表
        self.task_names = [task['name'] for task in self.metadata_parser.adversarial_tasks]      # ['center', 'race']
        # 构建 tile 索引映射
        self._build_tile_list()
    
    def _build_tile_list(self):
        """
        构建 tile_list:
            1. 筛选同时具有所有有效label的slide
            2. 统计每个slide的patch数量（从patch文件夹中获取）
        """
        valid_slides = 0
        self.labels = {}
        self.tiles_list = []

        cnt_invaild = 0
        # DDP要求：排序slide目录以保证所有进程遍历顺序一致
        slide_dirs = sorted(self.patches_dir.iterdir(), key=lambda d: d.name)
        for slide_pathes_dir in slide_dirs:
            slide_id = slide_pathes_dir.name
            
            # 如果指定了slide_ids，只处理这些slide（用于训练/验证集划分）
            if self.slide_ids is not None and slide_id not in self.slide_ids:
                continue

            # 检查标签是否有效
            labels = self.metadata_parser.get_adversarial_labels(slide_id)
            if not self.metadata_parser.is_valid_labels(labels):
                cnt_invaild += 1
                continue
            
            # 提取所有任务的标签ID（按任务顺序）
            label_ids = []
            for task_name in self.task_names:
                label_key = f'{task_name}_id'
                label_ids.append(labels[label_key])
            
            # 保存标签和patch路径
            self.labels[slide_id] = tuple(label_ids)
            
            # DDP要求：必须排序保证所有进程的tiles_list顺序一致
            patch_paths = sorted(slide_pathes_dir.glob('*.jpg'), key=lambda p: p.name)
            self.tiles_list.extend((slide_id, str(p)) for p in patch_paths)
            valid_slides += 1

        task_names_str = '/'.join(self.task_names)
        logger.info(f"标签无效或缺失slide个数: {cnt_invaild}")
        logger.info(f"筛选出 {valid_slides} 个有效slide（同时具有{task_names_str}标签）")
        logger.info(f"共构建 {len(self.tiles_list)} 个tile样本")
        
    def __len__(self) -> int:
        return len(self.tiles_list)

    def __getitem__(self, idx: int):
        """
        返回图像和标签
        如果 return_dict=True: 返回 {'image': tensor, 'labels': {task_name: label_id, ...}}
        如果 return_dict=False: 返回 (image, *label_ids) 
        """
        slide_id, patch_path = self.tiles_list[idx]
        with Image.open(patch_path) as img:
            image = img.convert('RGB')
        
        # 获取标签
        label_ids = self.labels[slide_id]
        
        # 应用变换
        if self.transform is not None:
            image = self.transform(image)
        else:
            # 默认转换为张量，避免 DataLoader collate 失败
            image = transforms.ToTensor()(image)
        
        if self.return_dict:
            # 返回字典格式
            labels_dict = {task_name: label_id for task_name, label_id in zip(self.task_names, label_ids)}
            return {'image': image, 'labels': labels_dict}
        else:
            # 返回元组格式
            return (image,) + label_ids


class WSIDistillationDataset(Dataset):
    """
    阶段2: 蒸馏数据集
    数据流设计：
     反向蒸馏: patch → Adversarial提取坏特征 → 反向梯度蒸馏损失  
     正向蒸馏: 根据idx从预提取特征加载对应的FM特征 → Teacher特征 → 蒸馏损失
    返回:
    - patch: patch tensor（用于Student和Adversarial Model）
    - teacher_features: 对应idx的FM特征
    """
    def __init__(self,
                 patches_dir: str, 
                 features_dir: str, 
                 transform_aug = None,
                 transform = None, 
                 slide_ids: Optional[List[str]] = None, 
                 model_names: List[str] = ['uni_v2', 'phikon_v2', 'virchow2'],
                 preload: bool = False,
                 compressed_dim: int = 512,
                 if_use_data_aug: bool = False
                 ):
        """
        Args:
            patches_dir: 预切好的patch图片目录（每个slide一个子文件夹）
            features_dir: 预提取特征目录（包含三个FM的特征）
            slide_ids: 指定使用的slide ID列表
            transform: 图像变换
            model_names: Foundation Model名称列表
            preload: 是否预加载所有特征到内存
            compressed_dim: 池化后的特征维度
        """
        self.patches_dir = Path(patches_dir)
        self.features_dir = Path(features_dir)
        self.transform = transform
        self.transform_aug = transform_aug
        self.model_names = model_names
        self.slide_ids = slide_ids
        self.preload = preload
        self.compressed_dim = compressed_dim
        self.if_use_data_aug = if_use_data_aug
        # tile级别的索引列表: [(slide_id, patch_path, tile_idx), ...]
        self.tiles_list = []
        
        # 预加载的特征缓存: {slide_id: tensor(N, concat_dim)}
        self.preloaded_features = {} if preload else None
        self._build_tile_list(slide_ids)
        # 如果启用preload，预加载所有特征
        if self.preload:
            self._preload_all_features()
    
    def _build_tile_list(self, slide_ids: Optional[List[str]] = None):
        """
        构建 tile_list:
        1. 遍历patches目录下的每个slide文件夹
        2. 收集所有jpg文件，提取tile_idx（从文件名中解析）
        3. 构建 (slide_id, patch_path, tile_idx) 索引
        """
        valid_slides = 0
        
        # DDP要求：排序slide目录以保证所有进程遍历顺序一致
        slide_dirs = sorted(self.patches_dir.iterdir(), key=lambda d: d.name)
        for slide_patches_dir in slide_dirs:
            if not slide_patches_dir.is_dir():
                continue
            slide_id = slide_patches_dir.name
            # 如果指定了slide_ids，只处理这些slide
            if slide_ids is not None and slide_id not in slide_ids:
                continue
            
            # DDP要求：必须排序保证所有进程的tiles_list顺序一致
            # 优化：按文件名（tile_idx）排序，比按Path对象排序更快
            patch_paths = list(slide_patches_dir.glob('*.jpg'))
            
            if len(patch_paths) == 0:
                logger.warning(f"未找到patch文件: {slide_id}")
                continue
            
            # 按文件名中的数字（tile_idx）排序，比sorted(glob())更高效
            patch_paths.sort(key=lambda p: int(p.stem))
            
            # 使用extend添加所有tiles
            self.tiles_list.extend((slide_id, str(p), int(p.stem)) for p in patch_paths)
            valid_slides += 1
        logger.info(f"收集到 {valid_slides} 个有效slide")
        logger.info(f"共构建 {len(self.tiles_list)} 个tile样本")

    def _pool_feature(self, feature: torch.Tensor, target_dim: int) -> torch.Tensor:
        """
        使用AdaptiveAvgPool在特征维度上进行池化，统一到 target_dim
        Args:
            feature: (N, D_in)
        Returns:
            (N, target_dim)
        """
        pooled = torch.nn.functional.adaptive_avg_pool1d(feature.unsqueeze(1), target_dim)  # (N, 1, target_dim)
        result = pooled.squeeze(1)  # (N, target_dim)
        return result
    
    def _load_and_process_slide_features(self, slide_id: str) -> torch.Tensor: 
        """
        对于某一张Slide,加载所有tile的特征，进行池化和concat
        Args:
            slide_id: slide ID
        Returns:
            processed_features: (N, compressed_dim * num_models) - N为该Slide的tile数量
        """
        slide_features = []
        
        for name in self.model_names:
            feature_path = self.features_dir / f'features_{name}' / f"{slide_id}.h5"
            try:
                with h5py.File(feature_path, 'r') as f:
                    # 读取该slide的所有特征
                    all_features = f['features'][:]  # (N, D)
                    feat_tensor = torch.from_numpy(all_features).float()  # (N, D)
                    # 池化到统一维度
                    pooled_feat = self._pool_feature(feat_tensor, self.compressed_dim)  # (N, compressed_dim)
                    slide_features.append(pooled_feat)
            except Exception as e:
                logger.error(f"加载特征失败: {slide_id}, model: {name}, 错误: {e}")
                raise
        # 在特征维度上concat
        concatenated = torch.cat(slide_features, dim=-1)  # (N, compressed_dim * num_models)
        return concatenated
    
    def _preload_all_features(self):
        """
        预加载所有slide的特征到内存
        """
        logger.info("开始预加载所有特征到内存...")
        for slide_id in tqdm(self.slide_ids, desc="预加载特征", disable=not is_main_process()):
            self.preloaded_features[slide_id] = self._load_and_process_slide_features(slide_id)
        logger.info(f"特征预加载完成，共加载 {len(self.preloaded_features)} 个slide的特征")

    def _load_single_tile_feature(self, slide_id: str, tile_idx: int) -> torch.Tensor:
        """
        只读取单个tile的特征，避免读取整个slide文件
        """
        tile_features = []
        for name in self.model_names:
            feature_path = self.features_dir / f'features_{name}' / f"{slide_id}.h5"
            try:
                # 使用 h5py 读取文件，不加载整个数组到内存
                with h5py.File(feature_path, 'r') as f:
                    # 直接通过索引读取单行数据，h5py支持磁盘切片读取
                    # f['features'] 是数据集对象，[tile_idx] 只会读取对应的一行
                    feature = f['features'][tile_idx]  # shape: (D_in,)
                    feat_tensor = torch.from_numpy(feature).float() # (D_in,)
                    # 调整维度以适配 _pool_feature: (N, D_in) -> (1, D_in)
                    pooled = self._pool_feature(feat_tensor.unsqueeze(0), self.compressed_dim) # (1, compressed_dim)
                    tile_features.append(pooled.squeeze(0)) # (compressed_dim,)
            except Exception as e:
                logger.error(f"加载单Tile特征失败: {slide_id}, tile_idx: {tile_idx}, model: {name}, 错误: {e}")
                raise
        # 在特征维度上concat
        return torch.cat(tile_features, dim=-1) # (compressed_dim * num_models,)
    
    def _load_tile_features(self, slide_id: str, tile_idx: int) -> torch.Tensor:
        """
        加载指定tile的FM特征（已经过池化和concat）
        Args:
            slide_id: slide ID
            tile_idx: tile在该slide中的索引
        Returns:
            features: (compressed_dim * num_models,)
        """
        if self.preload:
            return self.preloaded_features[slide_id][tile_idx]
        else:
            return self._load_single_tile_feature(slide_id, tile_idx)

    def __len__(self) -> int:
        return len(self.tiles_list)
    
    def __getitem__(self, idx: int) -> Dict:

        slide_id, patch_path, tile_idx = self.tiles_list[idx]
        
        # 使用上下文管理器读取图像，确保文件句柄及时关闭
        with Image.open(patch_path) as img:
            image = img.convert('RGB')
    
        # 加载对应的FM特征（已经过池化和concat）
        teacher_features = self._load_tile_features(slide_id, tile_idx)
        
        data_dict = {
            'patch': self.transform(image),
            'teacher_features': teacher_features,  # (compressed_dim * num_models,)
        }

        if self.if_use_data_aug:
            data_dict['patch_aug'] = self.transform_aug(image)
        return data_dict


def create_phase1_dataloaders(patches_dir: str, metadata_path: str, adversarial_tasks: List[Dict[str, str]], batch_size: int = 256, num_workers: int = 4, train_proportion: float = 0.7,random_seed: int = 42,) -> Tuple[DataLoader, DataLoader]:
    """
    创建阶段1的训练和验证数据加载器
    Args:
        patches_dir: 预先切好的patch图片目录
        metadata_path: 元数据文件路径
        adversarial_tasks: 对抗训练任务配置列表
        batch_size: 批次大小
        num_workers: 数据加载线程数
        train_proportion: 训练集比例
        random_seed: 随机种子
    """
    parser = TCGAMetadataParser(metadata_path, adversarial_tasks=adversarial_tasks)
    
    # 1. 过滤无效slide
    # 获取parser中保留的所有有效patient_id
    valid_patient_ids = set(parser.get_all_patient_ids())
    
    patches_dir_path = Path(patches_dir)
    all_slide_dirs = [d for d in patches_dir_path.iterdir() if d.is_dir()]
    
    valid_slide_ids = []
    for d in all_slide_dirs:
        slide_id = d.name
        # 提取patient_id并检查是否有效
        patient_id = parser.extract_patient_id(slide_id)
        if patient_id in valid_patient_ids:
            valid_slide_ids.append(slide_id)
            
    logger.info(f"Phase1: 从 {len(all_slide_dirs)} 个slide中筛选出 {len(valid_slide_ids)} 个有效slide (基于Metadata过滤)")

    # 2. 分层划分数据集（按第一个任务的标签进行分层）
    from sklearn.model_selection import train_test_split
    from collections import Counter
    
    # 必须先排序以保证跨进程/跨运行的一致性
    valid_slide_ids.sort()
    
    # 为每个slide获取标签（使用第一个任务作为分层依据）
    first_task_name = adversarial_tasks[0]['name']
    slide_labels = []
    for slide_id in valid_slide_ids:
        labels = parser.get_adversarial_labels(slide_id)
        label_key = f'{first_task_name}_id'
        slide_labels.append(labels[label_key])
    
    # 使用分层划分
    train_slide_ids, val_slide_ids = train_test_split(
        valid_slide_ids,
        test_size=(1 - train_proportion),
        stratify=slide_labels,  # 关键：按标签分层
        random_state=random_seed
    )
    
    # 统计并打印类别分布
    logger.info(f"\n数据集划分统计:")
    logger.info(f"  总有效slide数: {len(valid_slide_ids)}")
    logger.info(f"  训练集slide数: {len(train_slide_ids)}")
    logger.info(f"  验证集slide数: {len(val_slide_ids)}")
    logger.info(f"  训练集比例: {train_proportion:.2%}")
    
    # 获取类别名称映射（用于显示）
    # 从parser的task_to_id_maps反向构建：id -> 类别名称
    label_to_name = {}
    if hasattr(parser, 'task_to_id_maps') and first_task_name in parser.task_to_id_maps:
        # task_to_id_maps[task_name] = {value: id}，我们需要反向：{id: value}
        label_to_name = {v: k for k, v in parser.task_to_id_maps[first_task_name].items()}
    
    # 计算各集合的类别分布
    train_labels = [parser.get_adversarial_labels(s)[f'{first_task_name}_id'] for s in train_slide_ids]
    val_labels = [parser.get_adversarial_labels(s)[f'{first_task_name}_id'] for s in val_slide_ids]
    all_labels = slide_labels
    
    total_counter = Counter(all_labels)
    train_counter = Counter(train_labels)
    val_counter = Counter(val_labels)
    
    logger.info(f"\n按 '{first_task_name}' 任务的类别分布 (分层抽样):")
    logger.info(f"  {'类别':<30} | {'总数':>6} | {'训练集':>8} | {'验证集':>8} | {'训练集比例':>10} ")
    logger.info(f"  {'-'*30}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}")
    
    for label_id in sorted(total_counter.keys()):
        label_name = label_to_name.get(label_id, f"Label_{label_id}")
        total = total_counter[label_id]
        train = train_counter.get(label_id, 0)
        val = val_counter.get(label_id, 0)
        train_ratio = train / total if total > 0 else 0
        logger.info(f"  {label_name:<30} | {total:>6} | {train:>8} | {val:>8} | {train_ratio:>9.1%} ")
    
    logger.info(f"  {'-'*30}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}")
    logger.info(f"  {'总计':<30} | {len(all_labels):>6} | {len(train_labels):>8} | {len(val_labels):>8} | {len(train_labels)/len(all_labels):>9.1%} ")
    
    # 数据增强
    train_transform = get_data_arg_transform_phase1()
    val_transform = get_transform_phase1()

    # 分别创建训练集和验证集
    logger.info("\n构建训练集...")
    train_dataset = AdversarialTrainingDataset(
        patches_dir=patches_dir,
        metadata_parser=parser,
        slide_ids=train_slide_ids,
        transform=train_transform,
    )
    logger.info("\n构建验证集...")
    val_dataset = AdversarialTrainingDataset(
        patches_dir=patches_dir,
        metadata_parser=parser,
        slide_ids=val_slide_ids,
        transform=val_transform,
    )

    # 创建DataLoader
    train_sampler = None
    if torch.distributed.is_initialized():
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset,shuffle=True)
        logger.info("Phase1: 使用 DistributedSampler (Train)")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_sampler = None
    if torch.distributed.is_initialized():
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


def create_phase2_dataloaders(patches_dir: str, features_dir: str, batch_size: int = 256, num_workers: int = 4, train_proportion: float = 0.7, random_seed: int = 42, preload: bool = False, compressed_dim: int = 512, if_use_data_aug: bool = False, input_size: int = 256, model_names: List[str] = None) -> Tuple[DataLoader, DataLoader]:
    """
    创建阶段2的训练和验证数据加载器
    Args:
        patches_dir: 预切好的patch图片目录（每个slide一个子文件夹）
        features_dir: 预提取特征目录（包含三个FM的特征）
        batch_size: 批次大小
        num_workers: 数据加载线程数
        train_proportion: 训练集比例
        random_seed: 随机种子
        preload: 是否预加载所有特征到内存
        compressed_dim: 池化后的特征维度
        if_use_data_aug: 是否使用数据增强
        input_size: 模型输入尺寸 (ResNet: 256, ViT/TinyViT: 224)
        model_names: Foundation Model名称列表，默认为None时使用['uni_v2', 'phikon_v2', 'virchow2']
    """
    # 如果未指定model_names，使用默认值
    if model_names is None:
        model_names = ['uni_v2', 'phikon_v2', 'virchow2']
        logger.warning(f"未指定model_names，使用默认值: {model_names}")
    # 从patches_dir中获取所有slide
    patches_dir_path = Path(patches_dir)
    slide_dirs = [d for d in patches_dir_path.iterdir() if d.is_dir()]
    slide_ids = [d.name for d in slide_dirs]
    
    random.seed(random_seed)
    # 必须排序后再shuffle以保证跨进程/跨运行的一致性
    slide_ids.sort()
    random.shuffle(slide_ids)
    
    num_train = int(len(slide_ids) * train_proportion)
    train_slide_ids = slide_ids[:num_train]
    val_slide_ids = slide_ids[num_train:]
    
    logger.info(f"\n数据集划分统计:")
    logger.info(f"  总slide数: {len(slide_ids)}")
    logger.info(f"  训练集slide数: {len(train_slide_ids)}")
    logger.info(f"  验证集slide数: {len(val_slide_ids)}")
    logger.info(f"  训练集比例: {train_proportion:.2%}")
    logger.info(f"  模型输入尺寸: {input_size}x{input_size}")
    
    # 训练集的数据增强在train外面加
    logger.info("\n构建训练集...")
    train_dataset = WSIDistillationDataset(
        patches_dir=patches_dir,
        features_dir=features_dir,
        transform_aug=get_train_transforms_phase2(input_size=input_size),
        transform=get_train_transforms_phase2_base(input_size=input_size),
        slide_ids=train_slide_ids,
        model_names=model_names,
        preload=preload,
        compressed_dim=compressed_dim,
        if_use_data_aug=if_use_data_aug
    )

    logger.info("\n构建验证集...")
    val_dataset = WSIDistillationDataset(
        patches_dir=patches_dir,
        features_dir=features_dir,
        transform_aug=None,
        transform=get_val_transform_phase2(input_size=input_size),
        slide_ids=val_slide_ids,
        model_names=model_names,
        preload=preload,
        compressed_dim=compressed_dim,
        if_use_data_aug=False
    )
    
    # 创建DataLoader
    train_sampler = None
    if torch.distributed.is_initialized():
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset,shuffle=True)
        logger.info("Phase2: 使用 DistributedSampler (Train)")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_sampler = None
    if torch.distributed.is_initialized():
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


