"""
全口义齿匹配模型 - 训练脚本
适配: torch 1.7.0 + RTX 2080 Ti

关键修改:
  1. AMP 使用方式兼容 torch 1.7
  2. 增加 torch.cuda.empty_cache() 防止显存碎片
  3. batch_size=8 适配 11GB 显存
"""
import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)

# ====== 修改点: torch 1.7 AMP 导入 ======
try:
    from torch.cuda.amp import GradScaler, autocast
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False
    print("警告: AMP 不可用，将使用 FP32 训练")

from config import ModelConfig, TrainConfig
from dataset import build_dataloaders
from model import build_model
from losses import MatchingLoss


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(all_labels, all_preds, all_probs):
    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, zero_division=0),
        'recall': recall_score(all_labels, all_preds, zero_division=0),
        'f1': f1_score(all_labels, all_preds, zero_division=0),
    }
    if len(set(all_labels)) > 1:
        metrics['auc'] = roc_auc_score(all_labels, all_probs)
    else:
        metrics['auc'] = 0.0

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    metrics['confusion_matrix'] = cm
    return metrics


class Trainer:
    def __init__(self, model_config: ModelConfig, train_config: TrainConfig):
        self.model_config = model_config
        self.train_config = train_config
        self.device = torch.device(
            train_config.device if torch.cuda.is_available() else 'cpu'
        )

        # 打印 GPU 信息
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            # 兼容旧版本PyTorch
            try:
                gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            except AttributeError:
                gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1024**3
            print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        print(f"设备: {self.device}")

        self.model = build_model(model_config).to(self.device)

        self.train_loader, self.val_loader, self.test_loader = build_dataloaders(
            train_config
        )

        self.criterion = MatchingLoss(use_focal=True, contrastive_weight=0.3)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
        )

        if train_config.scheduler == 'cosine':
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=max(train_config.num_epochs // 3, 1),
                T_mult=1,
                eta_min=train_config.min_lr,
            )
        elif train_config.scheduler == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5,
                patience=5, min_lr=train_config.min_lr,
            )

        # ====== 修改点: AMP 初始化 ======
        self.use_amp = train_config.use_amp and AMP_AVAILABLE and torch.cuda.is_available()
        if self.use_amp:
            self.scaler = GradScaler()
            print("已启用混合精度训练 (AMP)")
        else:
            self.scaler = None
            print("使用 FP32 训练")

        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.patience_counter = 0

        os.makedirs(train_config.checkpoint_dir, exist_ok=True)

    def train_one_epoch(self, epoch: int) -> dict:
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

            # ====== 修改点: torch 1.7 AMP 用法 ======
            if self.use_amp:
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

            if (batch_idx + 1) % self.train_config.log_interval == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(
                    f"  Epoch [{epoch}] Batch [{batch_idx+1}/{len(self.train_loader)}] "
                    f"Loss: {avg_loss:.4f} "
                    f"(CLS: {losses['cls_loss'].item():.4f}, "
                    f"CON: {losses['contrastive_loss'].item():.4f})"
                )

        num_batches = len(self.train_loader)
        metrics = compute_metrics(all_labels, all_preds, all_probs)
        metrics['avg_loss'] = total_loss / num_batches
        metrics['avg_cls_loss'] = total_cls_loss / num_batches
        metrics['avg_con_loss'] = total_con_loss / num_batches

        return metrics

    @torch.no_grad()
    def validate(self, loader=None) -> dict:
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
        metrics['avg_loss'] = total_loss / max(len(loader), 1)
        return metrics

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'model_config': self.model_config,
        }

        path = os.path.join(
            self.train_config.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'
        )
        torch.save(checkpoint, path)

        if is_best:
            best_path = os.path.join(
                self.train_config.checkpoint_dir, 'best_model.pth'
            )
            torch.save(checkpoint, best_path)
            print(f"  ★ 最佳模型已保存 (F1={metrics['f1']:.4f})")

    def train(self):
        print("=" * 70)
        print("开始训练 | 全口义齿匹配模型")
        print(f"Batch Size: {self.train_config.batch_size} | AMP: {self.use_amp}")
        print("=" * 70)

        for epoch in range(1, self.train_config.num_epochs + 1):
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{self.train_config.num_epochs}")
            print(f"{'='*70}")

            start_time = time.time()

            train_metrics = self.train_one_epoch(epoch)
            val_metrics = self.validate()

            current_lr = self.optimizer.param_groups[0]['lr']
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_metrics['avg_loss'])
            else:
                self.scheduler.step()

            elapsed = time.time() - start_time

            # ====== 显存清理 (2080Ti 11GB 建议) ======
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                mem_used = torch.cuda.max_memory_allocated() / 1024**3
                print(f"  GPU 峰值显存: {mem_used:.2f} GB")
                torch.cuda.reset_peak_memory_stats()

            print(f"  训练 - Loss: {train_metrics['avg_loss']:.4f} | "
                  f"Acc: {train_metrics['accuracy']:.4f} | "
                  f"F1: {train_metrics['f1']:.4f} | "
                  f"AUC: {train_metrics['auc']:.4f}")
            print(f"  验证 - Loss: {val_metrics['avg_loss']:.4f} | "
                  f"Acc: {val_metrics['accuracy']:.4f} | "
                  f"F1: {val_metrics['f1']:.4f} | "
                  f"AUC: {val_metrics['auc']:.4f}")
            print(f"  LR: {current_lr:.2e} | 耗时: {elapsed:.1f}s")

            cm = val_metrics['confusion_matrix']
            print(f"  混淆矩阵: TN={cm[0][0]} FP={cm[0][1]} FN={cm[1][0]} TP={cm[1][1]}")

            is_best = val_metrics['f1'] > self.best_val_f1
            if is_best:
                self.best_val_f1 = val_metrics['f1']
                self.best_epoch = epoch
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            if epoch % self.train_config.save_interval == 0 or is_best:
                self.save_checkpoint(epoch, val_metrics, is_best)

            if self.patience_counter >= self.train_config.early_stopping_patience:
                print(f"\n早停! 最佳epoch: {self.best_epoch}, F1: {self.best_val_f1:.4f}")
                break

        # 测试
        print(f"\n{'='*70}")
        print("在测试集上评估最佳模型")
        print(f"{'='*70}")

        best_path = os.path.join(self.train_config.checkpoint_dir, 'best_model.pth')
        if os.path.exists(best_path):
            checkpoint = torch.load(best_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])

        test_metrics = self.validate(self.test_loader)
        print(f"  测试 - Acc: {test_metrics['accuracy']:.4f} | "
              f"P: {test_metrics['precision']:.4f} | "
              f"R: {test_metrics['recall']:.4f} | "
              f"F1: {test_metrics['f1']:.4f} | "
              f"AUC: {test_metrics['auc']:.4f}")

        cm = test_metrics['confusion_matrix']
        print(f"  混淆矩阵: TN={cm[0][0]} FP={cm[0][1]} FN={cm[1][0]} TP={cm[1][1]}")

        return test_metrics


def main():
    model_config = ModelConfig(
        backbone='resnet34',
        feature_dim=512,
        shared_backbone=False,
        pretrained=True,
    )
    train_config = TrainConfig(
        data_root='./MatchingData',
        labels_file='./MatchingData/labels.csv',
        batch_size=8,        # RTX 2080 Ti 安全值
        num_epochs=100,
        learning_rate=1e-4,
        use_amp=True,        # 务必开启
    )

    set_seed(train_config.seed)
    trainer = Trainer(model_config, train_config)
    trainer.train()


if __name__ == '__main__':
    main()