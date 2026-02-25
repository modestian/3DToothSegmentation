"""
全口义齿匹配模型 - 损失函数
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss: 解决正负样本不平衡问题
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  [B, 1]
            targets: [B]
        """
        bce_loss = F.binary_cross_entropy_with_logits(
            logits.squeeze(-1), targets, reduction='none'
        )
        
        probs = torch.sigmoid(logits.squeeze(-1))
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        focal_loss = focal_weight * bce_loss
        
        return focal_loss.mean()


class MatchingLoss(nn.Module):
    """
    组合损失函数:
    1. BCE Loss / Focal Loss: 分类损失
    2. Contrastive Loss: 让匹配对的特征更近，不匹配对的特征更远
    """
    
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
            weight = torch.tensor(class_weights) if class_weights else None
            self.cls_loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=weight[1] / weight[0] if weight is not None else None
            )
    
    def contrastive_loss(
        self,
        dental_feat: torch.Tensor,
        jaw_feat: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        对比损失:
        - label=1 (匹配): 最小化特征距离
        - label=0 (不匹配): 最大化特征距离 (至少margin)
        """
        # L2距离
        distances = F.pairwise_distance(dental_feat, jaw_feat, p=2)
        
        # 对比损失
        pos_loss = labels * distances.pow(2)
        neg_loss = (1 - labels) * F.relu(self.contrastive_margin - distances).pow(2)
        
        return (pos_loss + neg_loss).mean()
    
    def forward(self, model_output: dict, targets: torch.Tensor) -> dict:
        """
        Args:
            model_output: 模型输出字典
            targets: [B] 标签 (0或1)
        
        Returns:
            dict: 各项损失和总损失
        """
        logits = model_output['logits']
        dental_feat = model_output['dental_feat']
        jaw_feat = model_output['jaw_feat']
        
        # 分类损失
        cls_loss = self.cls_loss_fn(logits, targets)
        
        # 对比损失
        con_loss = self.contrastive_loss(dental_feat, jaw_feat, targets)
        
        # 总损失
        total_loss = cls_loss + self.contrastive_weight * con_loss
        
        return {
            'total_loss': total_loss,
            'cls_loss': cls_loss,
            'contrastive_loss': con_loss,
        }