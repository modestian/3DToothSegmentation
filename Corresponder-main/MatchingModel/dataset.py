"""
全口义齿匹配模型 - 数据集定义
"""
import os
import csv
import random
from typing import Optional, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class ToothMatchingDataset(Dataset):
    """
    牙列-无牙颌匹配数据集
    
    数据组织方式:
        data_root/
        ├── train/
        │   ├── sample_001/
        │   │   ├── dental_depth.png
        │   │   ├── dental_normal.png
        │   │   ├── jaw_depth.png
        │   │   └── jaw_normal.png
        │   └── ...
        └── labels.csv    # 格式: sample_id, label
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        labels_file: str = None,
        image_size: Tuple[int, int] = (256, 256),
        use_augmentation: bool = False,
    ):
        self.data_root = data_root
        self.split = split
        self.image_size = image_size
        self.use_augmentation = use_augmentation and (split == 'train')
        
        # 加载样本列表
        self.split_dir = os.path.join(data_root, split)
        self.samples = sorted([
            d for d in os.listdir(self.split_dir)
            if os.path.isdir(os.path.join(self.split_dir, d))
        ])
        
        # 加载标签
        self.labels = {}
        if labels_file and os.path.exists(labels_file):
            with open(labels_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.labels[row['sample_id']] = int(row['label'])
        
        # 图像变换
        self._build_transforms()
        
        print(f"[{split}] 加载 {len(self.samples)} 个样本")
        if self.labels:
            pos = sum(1 for s in self.samples if self.labels.get(s, 0) == 1)
            neg = len(self.samples) - pos
            print(f"  正样本: {pos}, 负样本: {neg}, 比例: {pos/(pos+neg):.2%}")
    
    def _build_transforms(self):
        """构建数据增强和预处理管道"""
        
        # 通用预处理
        self.base_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
        ])
        
        # 训练时增强 (对深度图和法线图分别处理)
        if self.use_augmentation:
            self.spatial_augment = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.05, 0.05),
                    scale=(0.95, 1.05),
                ),
            ])
            self.color_augment = transforms.Compose([
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1,
                ),
            ])
        
        # 标准化 (深度图和法线图使用不同的标准化)
        self.depth_normalize = transforms.Normalize(
            mean=[0.5], std=[0.5]
        )
        self.normal_normalize = transforms.Normalize(
            mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
        )
    
    def _load_and_preprocess(
        self, 
        depth_path: str, 
        normal_path: str,
        apply_augment: bool = False,
        seed: int = None,
    ) -> torch.Tensor:
        """
        加载并预处理深度图和法线图，拼接为4通道张量
        
        Returns:
            tensor: shape [4, H, W] (1ch depth + 3ch normal)
        """
        # 加载图像
        depth_img = Image.open(depth_path).convert('L')    # 灰度图
        normal_img = Image.open(normal_path).convert('RGB')  # RGB图
        
        if apply_augment and self.use_augmentation:
            # 使用相同的随机种子确保空间变换一致
            if seed is not None:
                random.seed(seed)
                torch.manual_seed(seed)
            depth_img = self.spatial_augment(depth_img)
            
            random.seed(seed)
            torch.manual_seed(seed)
            normal_img = self.spatial_augment(normal_img)
            
            # 颜色增强仅对法线图
            normal_img = self.color_augment(normal_img)
        
        # 转为张量并resize
        depth_tensor = self.base_transform(depth_img)     # [1, H, W]
        normal_tensor = self.base_transform(normal_img)    # [3, H, W]
        
        # 标准化
        depth_tensor = self.depth_normalize(depth_tensor)
        normal_tensor = self.normal_normalize(normal_tensor)
        
        # 拼接: [4, H, W]
        combined = torch.cat([depth_tensor, normal_tensor], dim=0)
        
        return combined
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        sample_id = self.samples[idx]
        sample_dir = os.path.join(self.split_dir, sample_id)
        
        # 文件路径
        dental_depth_path = os.path.join(sample_dir, 'dental_depth.png')
        dental_normal_path = os.path.join(sample_dir, 'dental_normal.png')
        jaw_depth_path = os.path.join(sample_dir, 'jaw_depth.png')
        jaw_normal_path = os.path.join(sample_dir, 'jaw_normal.png')
        
        # 确保空间增强对同一对图像一致
        augment_seed = random.randint(0, 2**32 - 1) if self.use_augmentation else None
        
        # 加载牙列 (深度+法线 → 4通道)
        dental_input = self._load_and_preprocess(
            dental_depth_path, dental_normal_path,
            apply_augment=self.use_augmentation,
            seed=augment_seed,
        )
        
        # 加载无牙颌 (深度+法线 → 4通道)
        jaw_input = self._load_and_preprocess(
            jaw_depth_path, jaw_normal_path,
            apply_augment=self.use_augmentation,
            seed=augment_seed,
        )
        
        # 标签
        label = self.labels.get(sample_id, 0)
        label_tensor = torch.tensor(label, dtype=torch.float32)
        
        return {
            'dental': dental_input,       # [4, H, W]
            'jaw': jaw_input,             # [4, H, W]
            'label': label_tensor,        # scalar
            'sample_id': sample_id,
        }


def build_dataloaders(config) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """构建训练/验证/测试数据加载器"""
    
    train_dataset = ToothMatchingDataset(
        data_root=config.data_root,
        split='train',
        labels_file=config.labels_file,
        image_size=config.image_size,
        use_augmentation=config.use_augmentation,
    )
    
    val_dataset = ToothMatchingDataset(
        data_root=config.data_root,
        split='val',
        labels_file=config.labels_file,
        image_size=config.image_size,
        use_augmentation=False,
    )
    
    test_dataset = ToothMatchingDataset(
        data_root=config.data_root,
        split='test',
        labels_file=config.labels_file,
        image_size=config.image_size,
        use_augmentation=False,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader, test_loader