"""Hierarchical Classification-guided Captioning model (HCC).

    ảnh --CLIP--> image_embeds, patch tokens
                   |--> Head L1 --> category  \\
                   |--> Head L2 --> object    /--> (gt | pred | mix) --> HierarchicalConditioner --> memory
    memory + <loại caption> + token trước đó --> Transformer Decoder (cross-attention) --> caption

Giai đoạn 1 chỉ dùng backbone + classifier (with_decoder=False). Giai đoạn 2 nạp lại trọng số
giai đoạn 1 rồi thêm conditioner + decoder.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from hcc.data.taxonomy import Taxonomy
from hcc.models.clip_backbone import CLIPBackbone
from hcc.models.conditioning import HierarchicalConditioner
from hcc.models.decoder import CaptionDecoder
from hcc.models.heads import HierarchicalClassifier
from hcc.utils import write_json


@dataclass
class ModelConfig:
    clip_name_or_path: str = "openai/clip-vit-base-patch32"
    clip_config: dict | None = None        # được điền sau khi dựng backbone -> dựng lại offline từ checkpoint
    local_files_only: bool = False
    head_hidden: int = 0
    head_dropout: float = 0.1
    d_model: int = 512
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 192
    vocab_size: int = 0
    use_cat: bool = True
    use_obj: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class HCCModel(nn.Module):
    def __init__(self, cfg: ModelConfig, taxonomy: Taxonomy, pretrained_clip: bool = True,
                 with_decoder: bool = True):
        super().__init__()
        self.cfg, self.taxonomy = cfg, taxonomy
        self.backbone = CLIPBackbone(cfg.clip_name_or_path, cfg.clip_config, pretrained=pretrained_clip,
                                     local_files_only=cfg.local_files_only)
        cfg.clip_config = self.backbone.config_dict()
        self.classifier = HierarchicalClassifier(self.backbone.embed_dim, taxonomy.n_cat, taxonomy.n_obj,
                                                 taxonomy.obj2cat, cfg.head_hidden, cfg.head_dropout)
        self.conditioner: HierarchicalConditioner | None = None
        self.decoder: CaptionDecoder | None = None
        if with_decoder:
            self.build_decoder()

    def build_decoder(self) -> None:
        c = self.cfg
        if c.vocab_size <= 0:
            raise ValueError("cfg.vocab_size phải > 0 để dựng decoder")
        self.conditioner = HierarchicalConditioner(
            self.taxonomy.n_cat, self.taxonomy.n_obj, c.d_model, self.backbone.hidden_size,
            self.backbone.embed_dim, self.backbone.n_tokens, c.use_cat, c.use_obj, c.dropout)
        self.decoder = CaptionDecoder(c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.d_ff, c.dropout, c.max_len)

    # ------------------------------------------------------------------ đặc trưng + phân loại
    def features(self, pixel_values: torch.Tensor):
        feats = self.backbone(pixel_values)
        cat_logits, obj_logits = self.classifier(feats["image_embeds"])
        return feats, cat_logits, obj_logits

    # ------------------------------------------------------------------ giai đoạn 1
    def stage1_loss(self, pixel_values, cat_ids, obj_ids, lam: float = 1.0, label_smoothing: float = 0.0,
                    obj_mode: str = "masked"):
        _, cl, ol = self.features(pixel_values)
        loss, stats = self.classifier.loss(cl, ol, cat_ids, obj_ids, lam, label_smoothing, obj_mode)
        return loss, stats, (cl, ol)

    # ------------------------------------------------------------------ chọn nhãn làm điều kiện
    def select_condition(self, cat_logits, obj_logits, gt_cat=None, gt_obj=None, source: str = "gt",
                         decode: str = "joint", p_pred: float = 0.5, noise_prob: float = 0.0,
                         null_prob: float = 0.0):
        """Chọn (category, object) đưa vào conditioner.

        source: "gt" (nhãn thật), "pred" (nhãn do head dự đoán, giải mã theo `decode`), "mix"
        (ngẫu nhiên từng mẫu: pred với xác suất p_pred, ngược lại gt).
        noise_prob: thay cặp nhãn bằng một đối tượng ngẫu nhiên (50% cùng category, 50% bất kỳ)
        -> mô phỏng lỗi phân loại lúc test để decoder không tin mù quáng vào nhãn.
        null_prob: thay bằng token NULL (label dropout) độc lập cho category và object.
        """
        B, dev = cat_logits.size(0), cat_logits.device
        if source in ("pred", "mix"):
            dec = self.classifier.decode(cat_logits.detach(), obj_logits.detach(), decode)
        if source == "gt":
            if gt_cat is None or gt_obj is None:
                raise ValueError("source='gt' cần gt_cat và gt_obj")
            cat, obj = gt_cat, gt_obj
        elif source == "pred":
            cat, obj = dec["cat"], dec["obj"]
        elif source == "mix":
            m = torch.rand(B, device=dev) < p_pred
            cat, obj = torch.where(m, dec["cat"], gt_cat), torch.where(m, dec["obj"], gt_obj)
        else:
            raise ValueError(f"source không hợp lệ: {source}")
        if noise_prob > 0:
            noisy = torch.rand(B, device=dev) < noise_prob
            rand_obj = torch.randint(0, self.taxonomy.n_obj, (B,), device=dev)
            sib = torch.multinomial(self.classifier.membership[cat].float(), 1).squeeze(1)
            new_obj = torch.where(torch.rand(B, device=dev) < 0.5, sib, rand_obj)
            new_cat = self.classifier.obj2cat[new_obj]
            cat, obj = torch.where(noisy, new_cat, cat), torch.where(noisy, new_obj, obj)
        if null_prob > 0:
            cat = torch.where(torch.rand(B, device=dev) < null_prob,
                              torch.full_like(cat, self.taxonomy.n_cat), cat)
            obj = torch.where(torch.rand(B, device=dev) < null_prob,
                              torch.full_like(obj, self.taxonomy.n_obj), obj)
        return cat, obj

    # ------------------------------------------------------------------ giai đoạn 2
    def stage2_loss(self, pixel_values, tokens_in, targets, gt_cat, gt_obj, *, cond_source: str = "gt",
                    decode: str = "joint", p_pred: float = 0.5, noise_prob: float = 0.0, null_prob: float = 0.0,
                    alpha: float = 0.0, lam: float = 1.0, cls_label_smoothing: float = 0.0,
                    cap_label_smoothing: float = 0.0, pad_id: int = 0):
        """L_stage2 = L_caption + alpha * L_aux, với L_aux = L_cat + lam * L_obj (nhãn thật)."""
        feats, cl, ol = self.features(pixel_values)
        cat, obj = self.select_condition(cl, ol, gt_cat, gt_obj, cond_source, decode, p_pred, noise_prob, null_prob)
        memory = self.conditioner(feats["tokens"], feats["image_embeds"], cat, obj)
        logits = self.decoder(tokens_in, memory)
        l_cap = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                                ignore_index=pad_id, label_smoothing=cap_label_smoothing)
        loss, stats = l_cap, {"loss_caption": float(l_cap.detach())}
        if alpha > 0:
            l_aux, st = self.classifier.loss(cl, ol, gt_cat, gt_obj, lam, cls_label_smoothing)
            loss = loss + alpha * l_aux
            stats.update({"loss_aux": float(l_aux.detach()), **st})
        return loss, stats

    # ------------------------------------------------------------------ sinh caption
    @torch.no_grad()
    def generate(self, pixel_values, type_ids: torch.Tensor, *, cond_source: str = "pred", gt_cat=None, gt_obj=None,
                 decode: str = "joint", **gen_kwargs) -> dict:
        feats, cl, ol = self.features(pixel_values)
        dec = self.classifier.decode(cl, ol, decode)
        if cond_source == "gt":
            if gt_cat is None or gt_obj is None:
                raise ValueError("cond_source='gt' cần gt_cat và gt_obj")
            cat, obj = gt_cat, gt_obj
        elif cond_source == "pred":
            cat, obj = dec["cat"], dec["obj"]
        else:
            raise ValueError(f"cond_source không hợp lệ: {cond_source}")
        memory = self.conditioner(feats["tokens"], feats["image_embeds"], cat, obj)
        ids = self.decoder.generate(memory, type_ids, **gen_kwargs)
        return {"ids": ids, "pred_cat": dec["cat"], "pred_obj": dec["obj"], "pred_conf": dec["conf"],
                "cond_cat": cat, "cond_obj": obj, "cat_logp": dec["cat_logp"], "joint_logp": dec["joint_logp"]}


# ====================================================================== checkpoint I/O
def label_maps(taxonomy: Taxonomy) -> dict:
    return {
        "category": {str(i): {"id": c, "display": taxonomy.category_display[i]} for i, c in enumerate(taxonomy.categories)},
        "object": {str(i): {"name": o["name"], "display": o["display"], "category": o["category"],
                            "parent_id": taxonomy.obj2cat[i]} for i, o in enumerate(taxonomy.objects)},
    }


def save_stage1(out_dir: str | Path, model: HCCModel, train_args: dict, metrics: dict, epoch: int,
                name: str = "best.pt", write_side_files: bool = True) -> Path:
    """Lưu gói giai đoạn 1: CLIP encoder + head L1 + head L2 + label mapping + model/train config."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    torch.save({
        "backbone": model.backbone.state_dict(), "classifier": model.classifier.state_dict(),
        "taxonomy": model.taxonomy.to_dict(), "model_config": model.cfg.to_dict(),
        "train_config": train_args, "metrics": metrics, "epoch": epoch,
    }, path)
    if write_side_files:  # bản đọc được bằng mắt
        model.taxonomy.save(out_dir / "taxonomy.json")
        write_json(label_maps(model.taxonomy), out_dir / "label_maps.json")
        write_json(model.cfg.to_dict(), out_dir / "model_config.json")
        write_json(train_args, out_dir / "train_config.json")
        write_json({"epoch": epoch, **metrics}, out_dir / "metrics.json")
    return path


def save_stage2(path: str | Path, model: HCCModel, train_args: dict, metrics: dict, epoch: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "taxonomy": model.taxonomy.to_dict(),
                "model_config": model.cfg.to_dict(), "train_config": train_args,
                "metrics": metrics, "epoch": epoch}, path)
    return path


def load_stage1_into(model: HCCModel, path: str | Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    t = ck["taxonomy"]
    if t["obj2cat"] != model.taxonomy.obj2cat or t["categories"] != model.taxonomy.categories:
        raise ValueError("Taxonomy trong checkpoint giai đoạn 1 KHÁC taxonomy hiện tại (nhãn sẽ bị lệch).")
    model.backbone.load_state_dict(ck["backbone"])
    model.classifier.load_state_dict(ck["classifier"])
    return ck


def load_model(path: str | Path, device: str | torch.device = "cpu"):
    """Dựng model từ checkpoint (giai đoạn 1 hoặc 2) HOÀN TOÀN OFFLINE. Trả về (model, checkpoint)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    tax = Taxonomy.from_dict(ck["taxonomy"])
    cfg = ModelConfig.from_dict(ck["model_config"])
    if "model" in ck:
        model = HCCModel(cfg, tax, pretrained_clip=False, with_decoder=cfg.vocab_size > 0)
        model.load_state_dict(ck["model"])
    else:
        model = HCCModel(cfg, tax, pretrained_clip=False, with_decoder=False)
        model.backbone.load_state_dict(ck["backbone"])
        model.classifier.load_state_dict(ck["classifier"])
    return model.to(device).eval(), ck
