"""MetaBlock (Pacheco & Krohling, IEEE JBHI 2021) trên embedding CLS của ViT — baseline attention nhẹ cho bài TAIMMA.

MetaBlock gốc dùng metadata để co giãn và dịch từng kênh đặc trưng ảnh rồi cho qua cổng:
    T = sigmoid( tanh( f(m) ⊙ h + g(m) ) ),   f(m) = BN(W_f m + b_f),  g(m) = BN(W_g m + b_g)
Bản gốc áp lên feature map CNN (mỗi kênh được nhân cùng một hệ số trên mọi vị trí). Với ViT, CLS là vector tổng
hợp của ảnh nên khối được áp lên CLS của từng ảnh (clin, derm), mỗi ảnh một khối f/g riêng (metablock.shared=false):

  clin -> backbone (dùng chung) -> CLS_c ┐                         ┌-> T_c ┐
  derm -> backbone (dùng chung) -> CLS_d ┼-> MetaBlock(meta) ------┼-> T_d ┴-> [T_c ‖ T_d] -> MLP 2 lớp -> [B, 11]
  meta [B, 34] ---------------------------┘
Như bản gốc, metadata chỉ đi vào qua khối MetaBlock, không nối thô vào đầu vào của head.
"""
import torch
from torch import nn

from .. import NUM_CLASSES
from .image_baseline import check_views, create_encoder


class MetaBlock(nn.Module):
    def __init__(self, d: int, meta_dim: int):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(meta_dim, d), nn.BatchNorm1d(d))
        self.g = nn.Sequential(nn.Linear(meta_dim, d), nn.BatchNorm1d(d))

    def forward(self, h: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(torch.tanh(self.f(meta) * h + self.g(meta)))


class MetaBlockFusion(nn.Module):
    uses_metadata = True

    def __init__(self, backbone: str, views, meta_dim: int, pretrained=True, img_size=224, grad_checkpointing=False,
                 drop_path_rate=0.0, trainable_blocks=None, shared=False, module_lr_mult=1.0, hidden=512,
                 dropout=0.3, num_classes=NUM_CLASSES):
        super().__init__()
        if meta_dim <= 0:
            raise ValueError("MetaBlock cần vector metadata (meta_dim > 0)")
        self.views = check_views(views)
        self.shared = bool(shared)
        self.module_lr_mult = float(module_lr_mult)
        self.encoder = create_encoder(backbone, pretrained, img_size, grad_checkpointing, drop_path_rate,
                                      trainable_blocks)
        d = self.encoder.num_features
        n_blocks = 1 if self.shared else len(self.views)
        self.blocks = nn.ModuleList([MetaBlock(d, meta_dim) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.Linear(d * len(self.views), hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, num_classes))
        self.last_explain: dict = {}

    def forward(self, batch: dict) -> torch.Tensor:
        feats = [self.encoder(batch["images"][v]) for v in self.views]          # CLS [B, D] mỗi ảnh
        meta = batch["meta"].to(feats[0].dtype)
        out = []
        for i, (v, h) in enumerate(zip(self.views, feats)):
            t = self.blocks[0 if self.shared else i](h, meta)
            out.append(t)
            # mức điều biến: độ lệch trung bình của cổng so với 0.5 (giá trị khi f, g = 0) -> ghi vào oof.csv
            self.last_explain[f"gate_{v}"] = (t.detach().float() - 0.5).abs().mean(1)
        return self.head(torch.cat(out, dim=1))

    def param_groups(self, lr: float, backbone_lr_mult: float):
        return [
            {"params": list(self.encoder.parameters()), "lr": lr * backbone_lr_mult},
            {"params": list(self.blocks.parameters()), "lr": lr * self.module_lr_mult},
            {"params": list(self.head.parameters()), "lr": lr},
        ]

    def normalization(self):
        cfg = self.encoder.pretrained_cfg
        return tuple(cfg.get("mean", (0.485, 0.456, 0.406))), tuple(cfg.get("std", (0.229, 0.224, 0.225)))

    def head_module(self) -> nn.Module:
        return self.head
