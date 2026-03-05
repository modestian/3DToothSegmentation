"""
全口义齿匹配模型 - 损失函数
适配: torch 1.7.0 (无 API 兼容问题)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss: 解决正负样本不平衡"""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(
            logits.squeeze(-1), targets, reduction='none'
        )
        probs = torch.sigmoid(logits.squeeze(-1))
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        return (focal_weight * bce_loss).mean()


class MatchingLoss(nn.Module):
    """BCE/Focal + 对比损失"""

    def __init__(
        self,
        use_focal: bool = True,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        contrastive_weight: float = 0.5,
        contrastive_margin: float = 1.0,
        class_weights: list = None,
    ):
        super().__init__()
        self.contrastive_weight = contrastive_weight
        self.contrastive_margin = contrastive_margin

        if use_focal:
            self.cls_loss_fn = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            pos_weight = None
            if class_weights and len(class_weights) == 2 and class_weights[0] > 0:
                pos_weight = torch.tensor([class_weights[1] / class_weights[0]])
            self.cls_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def contrastive_loss(self, dental_feat, jaw_feat, labels):
        distances = F.pairwise_distance(dental_feat, jaw_feat, p=2)
        pos_loss = labels * distances.pow(2)
        neg_loss = (1 - labels) * F.relu(self.contrastive_margin - distances).pow(2)
        return (pos_loss + neg_loss).mean()

    def forward(self, model_output: dict, targets: torch.Tensor) -> dict:
        logits = model_output['logits']
        dental_feat = model_output['dental_feat']
        jaw_feat = model_output['jaw_feat']

        cls_loss = self.cls_loss_fn(logits, targets)
        con_loss = self.contrastive_loss(dental_feat, jaw_feat, targets)
        total_loss = cls_loss + self.contrastive_weight * con_loss

        return {
            'total_loss': total_loss,
            'cls_loss': cls_loss,
            'contrastive_loss': con_loss,
        }