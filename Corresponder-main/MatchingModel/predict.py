"""
全口义齿匹配模型 - 推理脚本
适配: torch 1.7.0
"""
import os
import torch
from PIL import Image
from torchvision import transforms

from config import ModelConfig
from model import build_model


class ToothMatchingPredictor:
    """
    使用示例:
        predictor = ToothMatchingPredictor('best_model.pth')
        result = predictor.predict(
            dental_depth_path='dental_depth.png',
            dental_normal_path='dental_normal.png',
            jaw_depth_path='jaw_depth.png',
            jaw_normal_path='jaw_normal.png',
        )
        print(result['label'], result['probability'])
    """

    def __init__(self, checkpoint_path: str, device: str = None, threshold: float = 0.5):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.threshold = threshold

        # ====== 修改: torch 1.7 的 torch.load 无 weights_only 参数 ======
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if 'model_config' in checkpoint:
            model_config = checkpoint['model_config']
        else:
            model_config = ModelConfig()

        self.model = build_model(model_config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.image_size = model_config.image_size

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
        depth_img = Image.open(depth_path).convert('L')
        normal_img = Image.open(normal_path).convert('RGB')

        depth_tensor = self.depth_normalize(self.base_transform(depth_img))
        normal_tensor = self.normal_normalize(self.base_transform(normal_img))

        combined = torch.cat([depth_tensor, normal_tensor], dim=0)
        return combined.unsqueeze(0)

    @torch.no_grad()
    def predict(self, dental_depth_path, dental_normal_path,
                jaw_depth_path, jaw_normal_path) -> dict:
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
    def find_best_match(self, jaw_depth_path, jaw_normal_path,
                        dental_candidates: list) -> dict:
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

        scores.sort(key=lambda x: x['probability'], reverse=True)

        return {
            'best_match': scores[0] if scores else None,
            'all_scores': scores,
        }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='全口义齿匹配预测')
    parser.add_argument('--checkpoint', type=str, required=True)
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