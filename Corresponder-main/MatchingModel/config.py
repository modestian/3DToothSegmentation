"""
全口义齿匹配模型 - 配置文件
适配: torch 1.7.0 + torchvision 0.8.1 + RTX 2080 Ti (11GB)
"""
import os
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelConfig:
    """模型架构配置"""
    backbone: str = 'resnet34'
    image_size: Tuple[int, int] = (256, 256)
    in_channels: int = 4
    feature_dim: int = 512
    num_attention_heads: int = 8
    classifier_hidden_dims: List[int] = field(default_factory=lambda: [512, 256, 64])
    dropout: float = 0.3
    shared_backbone: bool = False
    pretrained: bool = True


@dataclass
class TrainConfig:
    """训练配置"""
    data_root: str = './MatchingData'
    labels_file: str = './MatchingData/labels.csv'
    checkpoint_dir: str = './MatchingCheckpoints'

    # ====== RTX 2080 Ti 适配 ======
    batch_size: int = 8           # 11GB 显存下安全值，可尝试 12
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4

    scheduler: str = 'cosine'
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    early_stopping_patience: int = 15
    class_weights: List[float] = field(default_factory=lambda: [1.0, 1.0])
    use_augmentation: bool = True

    device: str = 'cuda'
    use_amp: bool = True          # 2080Ti 支持 FP16，务必开启省显存
    num_workers: int = 4
    seed: int = 42

    log_interval: int = 10
    save_interval: int = 5

    # 图像尺寸 (与 ModelConfig 保持一致)
    image_size: Tuple[int, int] = (256, 256)


@dataclass
class PredictConfig:
    """推理配置"""
    checkpoint_path: str = './MatchingCheckpoints/best_model.pth'
    device: str = 'cuda'
    threshold: float = 0.5
    image_size: Tuple[int, int] = (256, 256)