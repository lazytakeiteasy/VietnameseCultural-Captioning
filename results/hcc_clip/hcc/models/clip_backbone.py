"""CLIP Image Encoder (HuggingFace) dùng làm backbone cho cả 3 cấp.

Đầu ra mỗi ảnh:
  * `image_embeds` [B, E]: embedding toàn cục đã chiếu (E = projection_dim, 512 với ViT-B/32) -> đưa
    vào head Level 1/Level 2 và vào token toàn cục của decoder;
  * `tokens` [B, 1+N, H]: CLS + N patch token (đã qua post-LayerNorm) -> memory cho cross-attention.

Hỗ trợ dựng lại encoder KHÔNG cần mạng từ `clip_config` lưu trong checkpoint (pretrained=False),
nên suy luận/đánh giá chạy hoàn toàn offline khi đã có file .pt.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CLIPBackbone(nn.Module):
    def __init__(self, name_or_path: str | None = None, clip_config: dict | None = None,
                 pretrained: bool = True, local_files_only: bool = False):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

        if pretrained:
            if not name_or_path:
                raise ValueError("pretrained=True cần name_or_path (tên HF hoặc thư mục local của CLIP).")
            self.clip = CLIPVisionModelWithProjection.from_pretrained(name_or_path, local_files_only=local_files_only)
        else:
            if clip_config is None:
                raise ValueError("pretrained=False cần clip_config.")
            self.clip = CLIPVisionModelWithProjection(CLIPVisionConfig.from_dict(clip_config))
        cfg = self.clip.config
        self.hidden_size: int = cfg.hidden_size
        self.embed_dim: int = cfg.projection_dim
        self.image_size: int = cfg.image_size
        self.n_tokens: int = (cfg.image_size // cfg.patch_size) ** 2 + 1
        self.grad_enabled: bool = True   # cờ bật/tắt gradient của encoder (dùng cho giai đoạn linear-probe)

    # ---------------------------------------------------------------- thông tin
    def config_dict(self) -> dict:
        return self.clip.config.to_dict()

    @property
    def layers(self) -> nn.ModuleList:
        return self.clip.vision_model.encoder.layers

    # ---------------------------------------------------------------- forward
    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.grad_enabled):
            out = self.clip(pixel_values=pixel_values)
            tokens = self.clip.vision_model.post_layernorm(out.last_hidden_state)
        return {"image_embeds": out.image_embeds, "tokens": tokens}

    # ---------------------------------------------------------------- freeze / unfreeze
    def freeze_all(self) -> None:
        for p in self.clip.parameters():
            p.requires_grad = False

    def unfreeze_last_n(self, n: int) -> list[nn.Module]:
        """Đóng băng toàn bộ rồi mở n khối transformer cuối + post-LN + projection."""
        self.freeze_all()
        if n <= 0:
            return []
        n = min(n, len(self.layers))
        mods = list(self.layers[-n:]) + [self.clip.vision_model.post_layernorm, self.clip.visual_projection]
        for m in mods:
            for p in m.parameters():
                p.requires_grad = True
        return mods

    def param_groups(self, n_unfrozen: int, base_lr: float, layer_decay: float = 0.8,
                     weight_decay: float = 0.05) -> list[dict]:
        """Nhóm tham số với LR giảm dần theo độ sâu (khối cuối lớn nhất) - giúp tránh quên kiến thức CLIP."""
        groups: list[dict] = []
        if n_unfrozen <= 0:
            return groups
        n = min(n_unfrozen, len(self.layers))
        top = [self.clip.vision_model.post_layernorm, self.clip.visual_projection]
        groups.append({"params": [p for m in top for p in m.parameters()], "lr": base_lr,
                       "weight_decay": weight_decay, "name": "enc_top", "role": "encoder"})
        for k in range(n):  # k = 0 là khối cuối
            blk = self.layers[len(self.layers) - 1 - k]
            groups.append({"params": list(blk.parameters()), "lr": base_lr * (layer_decay ** k),
                           "weight_decay": weight_decay, "name": f"enc_block_{len(self.layers) - 1 - k}",
                           "role": "encoder"})
        return groups
