"""
全口义齿匹配模型 - 配置文件
"""
import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelConfig:
    """模型架构配置"""
    # 主干网络选择: 'resnet18', 'resnet34', 'resnet50', 'efficientnet_b0'
    backbone: str = 'resnet34'
    
    # 输入图像尺寸
    image_size: Tuple[int, int] = (256, 256)
    
    # 每个分支的输入通道数 (深度图1ch + 法线图3ch = 4ch)
    in_channels: int = 4
    
    # 特征维度
    feature_dim: int = 512
    
    # 注意力头数
    num_attention_heads: int = 8
    
    # 分类头隐藏层维度
    classifier_hidden_dims: List[int] = field(default_factory=lambda: [512, 256, 64])
    
    # Dropout率
    dropout: float = 0.3
    
    # 是否共享两个分支的权重
    shared_backbone: bool = False
    
    # 是否使用预训练权重 (仅对标准3通道有效，4通道需要适配)
    pretrained: bool = True


@dataclass
class TrainConfig:
    """训练配置"""
    # 数据路径
    data_root: str = './MatchingData'
    labels_file: str = './MatchingData/labels.csv'
    
    # 模型保存路径
    checkpoint_dir: str = './MatchingCheckpoints'
    
    # 训练参数
    batch_size: int = 16
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    
    # 学习率调度
    scheduler: str = 'cosine'  # 'cosine', 'step', 'plateau'
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    
    # 早停
    early_stopping_patience: int = 15
    
    # 类别权重 (处理不平衡数据, [weight_for_0, weight_for_1])
    class_weights: List[float] = field(default_factory=lambda: [1.0, 1.0])
    
    # 数据增强
    use_augmentation: bool = True
    
    # 设备
    device: str = 'cuda'
    
    # 混合精度训练
    use_amp: bool = True
    
    # 多GPU
    num_workers: int = 4
    
    # 随机种子
    seed: int = 42
    
    # 日志
    log_interval: int = 10  # 每N个batch打印一次
    save_interval: int = 5   # 每N个epoch保存一次


@dataclass
class PredictConfig:
    """推理配置"""
    checkpoint_path: str = './MatchingCheckpoints/best_model.pth'
    device: str = 'cuda'
    threshold: float = 0.5  # 分类阈值
    image_size: Tuple[int, int] = (256, 256)