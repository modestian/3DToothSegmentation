"""
全口义齿匹配模型 - 工具函数
"""
import os
import csv
import random
import shutil
from typing import List, Tuple


def prepare_labels_csv(
    data_root: str,
    output_file: str,
    label_dict: dict = None,
):
    """
    生成 labels.csv 标签文件
    
    Args:
        data_root: 数据根目录
        output_file: 输出CSV路径
        label_dict: {sample_id: label} 字典，若为None则需要手动填写
    """
    all_samples = []
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(data_root, split)
        if os.path.exists(split_dir):
            for sample in sorted(os.listdir(split_dir)):
                if os.path.isdir(os.path.join(split_dir, sample)):
                    all_samples.append(sample)
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'label'])
        for sample_id in all_samples:
            label = label_dict.get(sample_id, 0) if label_dict else 0
            writer.writerow([sample_id, label])
    
    print(f"标签文件已生成: {output_file} ({len(all_samples)} 个样本)")


def organize_data(
    dental_depth_dir: str,
    dental_normal_dir: str,
    jaw_depth_dir: str,
    jaw_normal_dir: str,
    output_root: str,
    labels: dict,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
):
    """
    将分散的图像文件组织为项目所需的目录结构
    
    假设四个目录中的文件名相同 (如 001.png, 002.png, ...)
    """
    random.seed(seed)
    
    # 获取所有样本
    samples = sorted([
        f.replace('.png', '') for f in os.listdir(dental_depth_dir)
        if f.endswith('.png')
    ])
    
    random.shuffle(samples)
    
    n = len(samples)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    splits = {
        'train': samples[:n_train],
        'val': samples[n_train:n_train + n_val],
        'test': samples[n_train + n_val:],
    }
    
    label_rows = []
    
    for split, split_samples in splits.items():
        for sample_id in split_samples:
            sample_dir = os.path.join(output_root, split, sample_id)
            os.makedirs(sample_dir, exist_ok=True)
            
            # 复制文件
            shutil.copy2(
                os.path.join(dental_depth_dir, f'{sample_id}.png'),
                os.path.join(sample_dir, 'dental_depth.png'),
            )
            shutil.copy2(
                os.path.join(dental_normal_dir, f'{sample_id}.png'),
                os.path.join(sample_dir, 'dental_normal.png'),
            )
            shutil.copy2(
                os.path.join(jaw_depth_dir, f'{sample_id}.png'),
                os.path.join(sample_dir, 'jaw_depth.png'),
            )
            shutil.copy2(
                os.path.join(jaw_normal_dir, f'{sample_id}.png'),
                os.path.join(sample_dir, 'jaw_normal.png'),
            )
            
            label_rows.append([sample_id, labels.get(sample_id, 0)])
    
    # 写标签
    labels_file = os.path.join(output_root, 'labels.csv')
    with open(labels_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'label'])
        writer.writerows(label_rows)
    
    for split, split_samples in splits.items():
        print(f"  {split}: {len(split_samples)} 个样本")
    print(f"标签文件: {labels_file}")