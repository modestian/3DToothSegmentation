"""
全口义齿匹配模型 - 推理脚本
"""
import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from config import ModelConfig, PredictConfig
from model import build_model


class ToothMatchingPredictor:
    """
    全口义齿匹配预测器
    
    使用示例:
        predictor = ToothMatchingPredictor('best_model.pth')
        
        result = predictor.predict(
            dental_depth_path='dental_depth.png',
            dental_normal_path='dental_normal.png',
            jaw_depth_path='jaw_depth.png',
            jaw_normal_path='jaw_normal.png',
        )
        
        print(f"匹配结果: {result['prediction']}")
        print(f"匹配概率: {result['probability']:.4f}")
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = None,
        threshold: float = 0.5,
    ):
        # 设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.threshold = threshold
        
        # 加载模型
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 从检查点恢复配置
        if 'model_config' in checkpoint:
            model_config = checkpoint['model_config']
        else:
            model_config = ModelConfig()
        
        self.model = build_model(model_config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        self.image_size = model_config.image_size
        
        # 预处理
        self.base_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
        ])
        self.depth_normalize = transforms.Normalize(mean=[0.5], std=[0.5])
        self.normal_normalize = transforms.Normalize(
            mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
        )
        
        print(f"模型加载成功 | 设备: {self.device} | 阈值: {self.threshold}")
    
    def _preprocess(self, depth_path: str, normal_path: str) -> torch.Tensor:
        """预处理一对图像 → [1, 4, H, W]"""
        
        depth_img = Image.open(depth_path).convert('L')
        normal_img = Image.open(normal_path).convert('RGB')
        
        depth_tensor = self.depth_normalize(self.base_transform(depth_img))
        normal_tensor = self.normal_normalize(self.base_transform(normal_img))
        
        combined = torch.cat([depth_tensor, normal_tensor], dim=0)  # [4, H, W]
        return combined.unsqueeze(0)  # [1, 4, H, W]
    
    @torch.no_grad()
    def predict(
        self,
        dental_depth_path: str,
        dental_normal_path: str,
        jaw_depth_path: str,
        jaw_normal_path: str,
    ) -> dict:
        """
        单次预测
        
        Returns:
            dict:
                prediction: int (0或1)
                probability: float (匹配概率)
                label: str ('匹配' 或 '不匹配')
        """
        dental_input = self._preprocess(dental_depth_path, dental_normal_path).to(self.device)
        jaw_input = self._preprocess(jaw_depth_path, jaw_normal_path).to(self.device)
        
        output = self.model(dental_input, jaw_input)
        
        prob = output['probs'].squeeze().item()
        pred = 1 if prob >= self.threshold else 0
        
        return {
            'prediction': pred,
            'probability': prob,
            'label': '匹配' if pred == 1 else '不匹配',
            'confidence': prob if pred == 1 else 1 - prob,
        }
    
    @torch.no_grad()
    def batch_predict(self, sample_list: list) -> list:
        """
        批量预测
        
        Args:
            sample_list: [
                {
                    'dental_depth': path, 'dental_normal': path,
                    'jaw_depth': path, 'jaw_normal': path,
                },
                ...
            ]
        
        Returns:
            list of result dicts
        """
        results = []
        for sample in sample_list:
            result = self.predict(
                dental_depth_path=sample['dental_depth'],
                dental_normal_path=sample['dental_normal'],
                jaw_depth_path=sample['jaw_depth'],
                jaw_normal_path=sample['jaw_normal'],
            )
            results.append(result)
        
        return results
    
    @torch.no_grad()
    def find_best_match(
        self,
        jaw_depth_path: str,
        jaw_normal_path: str,
        dental_candidates: list,
    ) -> dict:
        """
        为一个无牙颌找到最佳匹配的牙列
        
        Args:
            jaw_depth_path: 无牙颌深度图
            jaw_normal_path: 无牙颌法线图
            dental_candidates: [
                {'id': '...', 'depth': path, 'normal': path},
                ...
            ]
        
        Returns:
            dict: 排序后的匹配结果
        """
        jaw_input = self._preprocess(jaw_depth_path, jaw_normal_path).to(self.device)
        
        scores = []
        for candidate in dental_candidates:
            dental_input = self._preprocess(
                candidate['depth'], candidate['normal']
            ).to(self.device)
            
            output = self.model(dental_input, jaw_input)
            prob = output['probs'].squeeze().item()
            
            scores.append({
                'candidate_id': candidate['id'],
                'probability': prob,
                'prediction': 1 if prob >= self.threshold else 0,
            })
        
        # 按概率降序排列
        scores.sort(key=lambda x: x['probability'], reverse=True)
        
        return {
            'best_match': scores[0] if scores else None,
            'all_scores': scores,
        }


# ============================================================
# 命令行入口
# ============================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='全口义齿匹配预测')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型权重路径')
    parser.add_argument('--dental-depth', type=str, required=True)
    parser.add_argument('--dental-normal', type=str, required=True)
    parser.add_argument('--jaw-depth', type=str, required=True)
    parser.add_argument('--jaw-normal', type=str, required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--device', type=str, default=None)
    
    args = parser.parse_args()
    
    predictor = ToothMatchingPredictor(
        checkpoint_path=args.checkpoint,
        device=args.device,
        threshold=args.threshold,
    )
    
    result = predictor.predict(
        dental_depth_path=args.dental_depth,
        dental_normal_path=args.dental_normal,
        jaw_depth_path=args.jaw_depth,
        jaw_normal_path=args.jaw_normal,
    )
    
    print(f"\n{'='*50}")
    print(f"  预测结果: {result['label']}")
    print(f"  匹配概率: {result['probability']:.4f}")
    print(f"  置信度:   {result['confidence']:.4f}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()