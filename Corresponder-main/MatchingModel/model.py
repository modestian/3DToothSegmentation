"""
全口义齿匹配模型 - 双分支交叉注意力网络
适配: torch 1.7.0 + torchvision 0.8.1

关键修改:
  1. torchvision pretrained API:  weights=... → pretrained=True
  2. MultiheadAttention:          移除 batch_first, 手动转置 (L,B,D)
  3. RTX 2080Ti:                  默认 resnet34 平衡性能与显存
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import List


# ============================================================
# 主干网络
# ============================================================

class BackboneEncoder(nn.Module):
    """4通道输入的 ResNet 特征提取器"""

    def __init__(
        self,
        backbone_name: str = 'resnet34',
        in_channels: int = 4,
        feature_dim: int = 512,
        pretrained: bool = True,
    ):
        super().__init__()

        # ====== 修改点 1: 使用旧版 pretrained=True/False ======
        if backbone_name == 'resnet18':
            base_model = models.resnet18(pretrained=pretrained)
            base_feat_dim = 512
        elif backbone_name == 'resnet34':
            base_model = models.resnet34(pretrained=pretrained)
            base_feat_dim = 512
        elif backbone_name == 'resnet50':
            base_model = models.resnet50(pretrained=pretrained)
            base_feat_dim = 2048
        else:
            raise ValueError(f"不支持的backbone: {backbone_name}")

        # 修改第一层卷积: 3ch → 4ch
        original_conv1 = base_model.conv1
        self.conv1 = nn.Conv2d(
            in_channels, 64,
            kernel_size=7, stride=2, padding=3, bias=False
        )

        if pretrained and in_channels == 4:
            with torch.no_grad():
                self.conv1.weight[:, :3] = original_conv1.weight
                self.conv1.weight[:, 3:4] = original_conv1.weight.mean(dim=1, keepdim=True)

        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool
        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4
        self.avgpool = base_model.avgpool

        self.feature_proj = nn.Sequential(
            nn.Linear(base_feat_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 4, H, W] → [B, feature_dim]"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.feature_proj(x)
        return x


# ============================================================
# 交叉注意力融合 (适配 torch 1.7: 无 batch_first)
# ============================================================

class CrossAttentionFusion(nn.Module):
    """
    交叉注意力模块

    ====== 修改点 2 ======
    torch 1.7 的 MultiheadAttention 不支持 batch_first 参数
    默认输入格式: (L, B, D)  即序列长度在第一维
    需要手动转置: (B, L, D) → (L, B, D)
    """

    def __init__(
        self,
        feature_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        # ====== 移除了 batch_first=True ======
        self.dental_to_jaw_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.jaw_to_dental_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.norm1 = nn.LayerNorm(feature_dim)
        self.norm2 = nn.LayerNorm(feature_dim)

        self.fusion_proj = nn.Sequential(
            nn.Linear(feature_dim * 4, feature_dim * 2),
            nn.BatchNorm1d(feature_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        dental_feat: torch.Tensor,
        jaw_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            dental_feat: [B, D]
            jaw_feat:    [B, D]
        Returns:
            fused: [B, D]
        """
        # ====== 修改: 转为 (L, B, D) 格式, L=1 ======
        # (B, D) → (B, 1, D) → (1, B, D)
        dental_seq = dental_feat.unsqueeze(0)  # [1, B, D]  (L=1, B, D)
        jaw_seq = jaw_feat.unsqueeze(0)        # [1, B, D]

        # 牙列关注无牙颌: query=dental, key/value=jaw
        d2j, _ = self.dental_to_jaw_attn(
            query=dental_seq, key=jaw_seq, value=jaw_seq
        )  # [1, B, D]
        d2j = d2j.squeeze(0)                             # [B, D]
        d2j = self.norm1(d2j + dental_feat)               # 残差连接

        # 无牙颌关注牙列: query=jaw, key/value=dental
        j2d, _ = self.jaw_to_dental_attn(
            query=jaw_seq, key=dental_seq, value=dental_seq
        )  # [1, B, D]
        j2d = j2d.squeeze(0)                             # [B, D]
        j2d = self.norm2(j2d + jaw_feat)                  # 残差连接

        # 差异与相似特征
        diff_feat = torch.abs(dental_feat - jaw_feat)     # [B, D]
        prod_feat = dental_feat * jaw_feat                 # [B, D]

        # 拼接: [B, 4D] → [B, D]
        combined = torch.cat([d2j, j2d, diff_feat, prod_feat], dim=1)
        fused = self.fusion_proj(combined)

        return fused


# ============================================================
# 分类头
# ============================================================

class ClassificationHead(nn.Module):
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: List[int] = [256, 64],
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


# ============================================================
# 完整模型
# ============================================================

class ToothMatchingNet(nn.Module):
    """双分支交叉注意力匹配网络"""

    def __init__(self, config=None):
        super().__init__()

        if config is None:
            from config import ModelConfig
            config = ModelConfig()

        self.config = config

        if config.shared_backbone:
            self.dental_encoder = BackboneEncoder(
                backbone_name=config.backbone,
                in_channels=config.in_channels,
                feature_dim=config.feature_dim,
                pretrained=config.pretrained,
            )
            self.jaw_encoder = self.dental_encoder
        else:
            self.dental_encoder = BackboneEncoder(
                backbone_name=config.backbone,
                in_channels=config.in_channels,
                feature_dim=config.feature_dim,
                pretrained=config.pretrained,
            )
            self.jaw_encoder = BackboneEncoder(
                backbone_name=config.backbone,
                in_channels=config.in_channels,
                feature_dim=config.feature_dim,
                pretrained=config.pretrained,
            )

        self.cross_attention = CrossAttentionFusion(
            feature_dim=config.feature_dim,
            num_heads=config.num_attention_heads,
            dropout=config.dropout,
        )

        self.classifier = ClassificationHead(
            input_dim=config.feature_dim,
            hidden_dims=config.classifier_hidden_dims,
            dropout=config.dropout,
        )

    def forward(self, dental_input, jaw_input):
        """
        Args:
            dental_input: [B, 4, H, W]
            jaw_input:    [B, 4, H, W]
        """
        dental_feat = self.dental_encoder(dental_input)
        jaw_feat = self.jaw_encoder(jaw_input)
        fused_feat = self.cross_attention(dental_feat, jaw_feat)
        logits = self.classifier(fused_feat)
        probs = torch.sigmoid(logits)

        return {
            'logits': logits,
            'probs': probs,
            'dental_feat': dental_feat,
            'jaw_feat': jaw_feat,
            'fused_feat': fused_feat,
        }

    def predict(self, dental_input, jaw_input, threshold=0.5):
        self.eval()
        with torch.no_grad():
            output = self.forward(dental_input, jaw_input)
            predictions = (output['probs'].squeeze(-1) >= threshold).long()
        return predictions


def build_model(config=None) -> ToothMatchingNet:
    model = ToothMatchingNet(config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")
    return model


if __name__ == '__main__':
    from config import ModelConfig
    config = ModelConfig()
    model = build_model(config)

    B = 4
    dental = torch.randn(B, 4, 256, 256)
    jaw = torch.randn(B, 4, 256, 256)

    output = model(dental, jaw)
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Probs: {output['probs'].squeeze().tolist()}")
    print(f"Predictions: {model.predict(dental, jaw).tolist()}")