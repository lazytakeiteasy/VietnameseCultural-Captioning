"""Hai classification head dùng chung một Image Encoder + ràng buộc phân cấp cha-con.

Thiết kế:
  * Head L1: embedding -> LayerNorm -> Dropout -> Linear(E, C)
  * Head L2: embedding -> LayerNorm -> Dropout -> Linear(E, O)  (O = số đối tượng, ~500)
  * Phân rã xác suất phân cấp:  P(obj) = P(cat) * P(obj | cat),  trong đó P(obj | cat) là softmax
    CHỈ trên các đối tượng con của cat (mask theo quan hệ cha-con).
  * Huấn luyện L2 với mask theo category đúng (teacher forcing): loss = CE trên các đối tượng cùng
    cha => học phân biệt "trong cùng nhóm", đúng với thứ bậc taxonomy.
  * Suy luận: "joint" (argmax log P(cat)+log P(obj|cat), tối ưu Bayes, luôn nhất quán cha-con),
    "topdown" (chọn cat rồi chọn obj trong cat), "flat" (hai head độc lập, có thể mâu thuẫn).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 0, dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(in_dim), nn.Dropout(dropout)]
        if hidden > 0:
            layers += [nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim)]
        else:
            layers += [nn.Linear(in_dim, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_cross_entropy(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                         label_smoothing: float = 0.0) -> torch.Tensor:
    """CE chỉ trên các lớp có mask=True; label smoothing chỉ rải trên các lớp hợp lệ."""
    masked = logits.float().masked_fill(~mask, NEG)
    logp = F.log_softmax(masked, dim=-1)
    nll = -logp.gather(1, target[:, None]).squeeze(1)
    if label_smoothing > 0:
        valid = mask.float()
        smooth = -(logp.masked_fill(~mask, 0.0) * valid).sum(-1) / valid.sum(-1).clamp(min=1.0)
        nll = (1 - label_smoothing) * nll + label_smoothing * smooth
    return nll.mean()


class HierarchicalClassifier(nn.Module):
    def __init__(self, embed_dim: int, n_cat: int, n_obj: int, obj2cat: list[int],
                 hidden: int = 0, dropout: float = 0.1):
        super().__init__()
        self.n_cat, self.n_obj = n_cat, n_obj
        self.cat_head = MLPHead(embed_dim, n_cat, hidden, dropout)
        self.obj_head = MLPHead(embed_dim, n_obj, hidden, dropout)
        o2c = torch.tensor(obj2cat, dtype=torch.long)
        member = torch.zeros(n_cat, n_obj, dtype=torch.bool)
        member[o2c, torch.arange(n_obj)] = True
        self.register_buffer("obj2cat", o2c)
        self.register_buffer("membership", member, persistent=False)

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cat_head(emb), self.obj_head(emb)

    # ------------------------------------------------------------------ loss
    def loss(self, cat_logits, obj_logits, cat_ids, obj_ids, lam: float = 1.0,
             label_smoothing: float = 0.0, obj_mode: str = "masked") -> tuple[torch.Tensor, dict]:
        """L_stage1 = L_category + lambda * L_object."""
        l_cat = F.cross_entropy(cat_logits.float(), cat_ids, label_smoothing=label_smoothing)
        if obj_mode == "masked":
            l_obj = masked_cross_entropy(obj_logits, obj_ids, self.membership[cat_ids], label_smoothing)
        elif obj_mode == "flat":
            l_obj = F.cross_entropy(obj_logits.float(), obj_ids, label_smoothing=label_smoothing)
        else:
            raise ValueError(f"obj_mode không hợp lệ: {obj_mode}")
        return l_cat + lam * l_obj, {"loss_cat": float(l_cat.detach()), "loss_obj": float(l_obj.detach())}

    # ------------------------------------------------------------------ giải mã
    def joint_log_probs(self, cat_logits: torch.Tensor, obj_logits: torch.Tensor):
        """log P(obj) = log P(cat(obj)) + log P(obj | cat(obj)) cho mọi đối tượng. Trả về ([B,O], [B,C])."""
        cat_logp = F.log_softmax(cat_logits.float(), dim=-1)
        ol = obj_logits.float()
        masked = ol.unsqueeze(1).masked_fill(~self.membership.unsqueeze(0), NEG)   # [B,C,O]
        logz = torch.logsumexp(masked, dim=-1)                                      # [B,C]
        obj_given_cat = ol - logz[:, self.obj2cat]
        return cat_logp[:, self.obj2cat] + obj_given_cat, cat_logp

    @torch.no_grad()
    def decode(self, cat_logits: torch.Tensor, obj_logits: torch.Tensor, mode: str = "joint") -> dict:
        joint, cat_logp = self.joint_log_probs(cat_logits, obj_logits)
        if mode == "joint":
            obj = joint.argmax(-1)
            cat = self.obj2cat[obj]
        elif mode == "topdown":
            cat = cat_logits.argmax(-1)
            masked = obj_logits.float().masked_fill(~self.membership[cat], NEG)
            obj = masked.argmax(-1)
        elif mode == "flat":
            cat = cat_logits.argmax(-1)
            obj = obj_logits.argmax(-1)
        else:
            raise ValueError(f"mode giải mã không hợp lệ: {mode}")
        return {"cat": cat, "obj": obj, "joint_logp": joint, "cat_logp": cat_logp,
                "conf": joint.gather(1, obj[:, None]).squeeze(1).exp()}
