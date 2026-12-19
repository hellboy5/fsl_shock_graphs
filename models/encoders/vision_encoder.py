# models/encoders/vision_encoder.py
import torch
import torch.nn as nn
from models.backbones.resnet12 import resnet12


class VisionEncoder(nn.Module):
    """
    Matched ResNet-12 vision-only control implementing the uniform
    `forward_features(imgs, graphs, return_local)` contract.
    """
    supports_null_graph: bool = False

    def __init__(self, dropblock_keep_prob: float = 0.9):
        super().__init__()
        self.cnn = resnet12(keep_prob=float(dropblock_keep_prob))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 640

    @staticmethod
    def _center(x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=-1, keepdim=True)

    def forward_features(self, imgs=None, graphs=None, return_local: bool = False):
        f4 = self.cnn(imgs)  # [B, 640, 5, 5]
        global_emb = self._center(self.avgpool(f4).flatten(1))
        if not return_local:
            return global_emb
        B, C, H, W = f4.shape
        tokens = self._center(f4.flatten(2).transpose(1, 2))  # [B, 25, 640]
        mask = torch.ones((B, H * W), dtype=torch.bool, device=f4.device)
        return global_emb, tokens, mask

    def on_epoch_start(self, epoch: int) -> bool:
        return False

    def log_summary(self) -> str:
        return ""
