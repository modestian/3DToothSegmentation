"""
全口义齿匹配模型 - 训练脚本
"""
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)

from config import ModelConfig, TrainConfig
from dataset import build_dataloaders
from model import build_model
from losses import MatchingLoss


def set_seed(seed: int):
    """固定随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(all_labels, all_preds, all_probs):
    """计算评估指标"""
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0),
    }
    
    # AUC需要两个类别都存在
    if len(set(all_labels)) > 1:
        metrics['auc'] = roc_auc_score(all_labels, all_probs)
    else:
        metrics['auc'] = 0.0
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    metrics['confusion_matrix'] = cm
    
    return metrics


class Trainer:
    """训练器"""
    
    def __init__(self, model_config: ModelConfig, train_config: TrainConfig):
        self.model_config = model_config
        self.train_config = train_config
        self.device = torch.device(
            train_config.device if torch.cuda.is_available() else 'cpu'
        )
        
        print(f"使用设备: {self.device}")
        
        # 构建模型
        self.model = build_model(model_config).to(self.device)
        
        # 构建数据加载器
        self.train_loader, self.val_loader, self.test_loader = build_dataloaders(
            train_config
        )
        
        # 损失函数
        self.criterion = MatchingLoss(
            use_focal=True,
            contrastive_weight=0.3,
        )
        
        # 优化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
        )
        
        # 学习率调度器
        if train_config.scheduler == 'cosine':
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=train_config.num_epochs // 3,
                T_mult=1,
                eta_min=train_config.min_lr,
            )
        elif train_config.scheduler == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                min_lr=train_config.min_lr,
            )
        
        # 混合精度
        self.scaler = GradScaler() if train_config.use_amp else None
        
        # 最佳模型跟踪
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        
        # 确保checkpoint目录存在
        os.makedirs(train_config.checkpoint_dir, exist_ok=True)
    
    def train_one_epoch(self, epoch: int) -> dict:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        total_cls_loss = 0.0
        total_con_loss = 0.0
        all_labels = []
        all_preds = []
        all_probs = []
        
        for batch_idx, batch in enumerate(self.train_loader):
            dental = batch['dental'].to(self.device)
            jaw = batch['jaw'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.scaler:
                with autocast():
                    output = self.model(dental, jaw)
                    losses = self.criterion(output, labels)
                    loss = losses['total_loss']
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(dental, jaw)
                losses = self.criterion(output, labels)
                loss = losses['total_loss']
                
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            # 记录
            total_loss += loss.item()
            total_cls_loss += losses['cls_loss'].item()
            total_con_loss += losses['contrastive_loss'].item()
            
            probs = output['probs'].squeeze(-1).detach().cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())
            
            # 日志
            if (batch_idx + 1) % self.train_config.log_interval == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(
                    f"  Epoch [{epoch}] Batch [{batch_idx+1}/{len(self.train_loader)}] "
                    f"Loss: {avg_loss:.4f} "
                    f"(CLS: {losses['cls_loss'].item():.4f}, "
                    f"CON: {losses['contrastive_loss'].item():.4f})"
                )
        
        # 计算指标
        num_batches = len(self.train_loader)
        metrics = compute_metrics(all_labels, all_preds, all_probs)
        metrics['avg_loss'] = total_loss / num_batches
        metrics['avg_cls_loss'] = total_cls_loss / num_batches
        metrics['avg_con_loss'] = total_con_loss / num_batches
        
        return metrics
    
    @torch.no_grad()
    def validate(self, loader=None) -> dict:
        """验证"""
        self.model.eval()
        
        if loader is None:
            loader = self.val_loader
        
        total_loss = 0.0
        all_labels = []
        all_preds = []
        all_probs = []
        
        for batch in loader:
            dental = batch['dental'].to(self.device)
            jaw = batch['jaw'].to(self.device)
            labels = batch['label'].to(self.device)
            
            output = self.model(dental, jaw)
            losses = self.criterion(output, labels)
            
            total_loss += losses['total_loss'].item()
            
            probs = output['probs'].squeeze(-1).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())
        
        metrics = compute_metrics(all_labels, all_preds, all_probs)
        metrics['avg_loss'] = total_loss / len(loader)
        
        return metrics
    
    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'model_config': self.model_config,
        }
        
        # 定期保存
        path = os.path.join(
            self.train_config.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'
        )
        torch.save(checkpoint, path)
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(
                self.train_config.checkpoint_dir, 'best_model.pth'
            )
            torch.save(checkpoint, best_path)
            print(f"  ★ 最佳模型已保存 (F1={metrics['f1']:.4f})")
    
    def train(self):
        """完整训练流程"""
        print("=" * 70)
        print("开始训练 全口义齿匹配模型")
        print("=" * 70)
        
        for epoch in range(1, self.train_config.num_epochs + 1):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{self.train_config.num_epochs}")
            print(f"{'='*70}")
            
            start_time = time.time()
            
            # 训练
            train_metrics = self.train_one_epoch(epoch)
            
            # 验证
            val_metrics = self.validate()
            
            # 学习率调度
            current_lr = self.optimizer.param_groups[0]['lr']
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_metrics['avg_loss'])
            else:
                self.scheduler.step()
            
            elapsed = time.time() - start_time
            
            # 打印结果
            print(f"\n  训练 - Loss: {train_metrics['avg_loss']:.4f} | "
                  f"Acc: {train_metrics['accuracy']:.4f} | "
                  f"F1: {train_metrics['f1']:.4f} | "
                  f"AUC: {train_metrics['auc']:.4f}")
            print(f"  验证 - Loss: {val_metrics['avg_loss']:.4f} | "
                  f"Acc: {val_metrics['accuracy']:.4f} | "
                  f"F1: {val_metrics['f1']:.4f} | "
                  f"AUC: {val_metrics['auc']:.4f}")
            print(f"  LR: {current_lr:.2e} | 耗时: {elapsed:.1f}s")
            
            # 混淆矩阵
            cm = val_metrics['confusion_matrix']
            print(f"  混淆矩阵: TN={cm[0][0]} FP={cm[0][1]} FN={cm[1][0]} TP={cm[1][1]}")
            
            # 检查是否为最佳
            is_best = val_metrics['f1'] > self.best_val_f1
            if is_best:
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # 保存检查点
            if epoch % self.train_config.save_interval == 0 or is_best:
                self.save_checkpoint(epoch, val_metrics, is_best)
            
            # 早停
            if self.patience_counter >= self.train_config.early_stopping_patience:
                print(f"\n早停! 最佳epoch: {self.best_epoch}, F1: {self.best_val_f1:.4f}")
                break
        
        # 最终测试
        print(f"\n{'='*70}")
        print("在测试集上评估最佳模型")
        print(f"{'='*70}")
        
        # 加载最佳模型
        best_path = os.path.join(self.train_config.checkpoint_dir, 'best_model.pth')
        if os.path.exists(best_path):
            checkpoint = torch.load(best_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        test_metrics = self.validate(self.test_loader)
        print(f"  测试 - Acc: {test_metrics['accuracy']:.4f} | "
              f"Precision: {test_metrics['precision']:.4f} | "
              f"Recall: {test_metrics['recall']:.4f} | "
              f"F1: {test_metrics['f1']:.4f} | "
              f"AUC: {test_metrics['auc']:.4f}")
        
        cm = test_metrics['confusion_matrix']
        print(f"  混淆矩阵: TN={cm[0][0]} FP={cm[0][1]} FN={cm[1][0]} TP={cm[1][1]}")
        
        return test_metrics


def main():
    # 配置
    model_config = ModelConfig(
        backbone='resnet34',
        feature_dim=512,
        shared_backbone=False,
        pretrained=True,
    )
    
    train_config = TrainConfig(
        data_root='./MatchingData',
        labels_file='./MatchingData/labels.csv',
        batch_size=16,
        num_epochs=100,
        learning_rate=1e-4,
    )
    
    # 固定随机种子
    set_seed(train_config.seed)
    
    # 训练
    trainer = Trainer(model_config, train_config)
    trainer.train()


if __name__ == '__main__':
    main()