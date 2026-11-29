"""Hierarchical Conditioning Module.

Biến (ảnh, nhãn Level 1, nhãn Level 2) thành chuỗi "memory token" để Transformer Decoder
truy cập bằng cross-attention:

    memory = [ CAT_token , OBJ_token , GLOBAL_token , PATCH_1 ... PATCH_N ]

  * CAT_token  = Embedding_cat[category]    (nhãn Level 1, đã dự đoán hoặc ground-truth)
  * OBJ_token  = Embedding_obj[object]      (nhãn Level 2)
  * GLOBAL     = Linear(image_embeds)       (vector đặc trưng ảnh toàn cục của CLIP)
  * PATCH_k    = Linear(patch token CLIP) + positional embedding học được

Mỗi nhóm token cộng thêm một "type embedding" (patch/global/cat/obj) để decoder phân biệt nguồn
thông tin. Chỉ số bằng n_cat / n_obj (hàng cuối của bảng embedding) là token NULL, dùng cho
"label dropout" khi huấn luyện để decoder không phụ thuộc tuyệt đối vào nhãn.

Thí nghiệm đối chứng chỉ cần bật/tắt cờ: A = (use_cat=False,use_obj=False), B = (True,False),
C/D = (True,True).
"""
from __future__ import annotations

import torch
import torch.nn as nn

TYPE_PATCH, TYPE_GLOBAL, TYPE_CAT, TYPE_OBJ = 0, 1, 2, 3


class HierarchicalConditioner(nn.Module):
    def __init__(self, n_cat: int, n_obj: int, d_model: int, patch_dim: int, embed_dim: int,
                 n_tokens: int, use_cat: bool = True, use_obj: bool = True, dropout: float = 0.1):
        super().__init__()
        self.use_cat, self.use_obj = use_cat, use_obj
        self.n_cat, self.n_obj = n_cat, n_obj
        self.cat_emb = nn.Embedding(n_cat + 1, d_model)     # +1: token NULL
        self.obj_emb = nn.Embedding(n_obj + 1, d_model)
        self.type_emb = nn.Embedding(4, d_model)
        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.global_proj = nn.Linear(embed_dim, d_model)
        self.patch_pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        for emb in (self.cat_emb, self.obj_emb, self.type_emb):
            nn.init.normal_(emb.weight, std=0.02)
        nn.init.normal_(self.patch_pos, std=0.02)

    def forward(self, tokens: torch.Tensor, image_embeds: torch.Tensor,
                cat_ids: torch.Tensor | None = None, obj_ids: torch.Tensor | None = None) -> torch.Tensor:
        te = self.type_emb.weight
        parts: list[torch.Tensor] = []
        if self.use_cat:
            if cat_ids is None:
                raise ValueError("use_cat=True nhưng không truyền cat_ids")
            parts.append((self.cat_emb(cat_ids) + te[TYPE_CAT]).unsqueeze(1))
        if self.use_obj:
            if obj_ids is None:
                raise ValueError("use_obj=True nhưng không truyền obj_ids")
            parts.append((self.obj_emb(obj_ids) + te[TYPE_OBJ]).unsqueeze(1))
        parts.append((self.global_proj(image_embeds) + te[TYPE_GLOBAL]).unsqueeze(1))
        parts.append(self.patch_proj(tokens) + self.patch_pos[:, : tokens.size(1)] + te[TYPE_PATCH])
        return self.drop(self.norm(torch.cat(parts, dim=1)))
