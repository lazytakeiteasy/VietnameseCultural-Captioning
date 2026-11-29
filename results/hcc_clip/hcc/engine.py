"""Vòng huấn luyện / đánh giá dùng chung cho các script.

Giai đoạn 1: huấn luyện CLIP encoder (một phần) + Head L1 + Head L2 với  L = L_cat + lambda * L_obj.
Giai đoạn 2: huấn luyện conditioner + decoder với  L = L_caption + alpha * L_aux  (xem EXPERIMENTS).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from hcc.data.captions import CAPTION_TYPES
from hcc.metrics.captioning import evaluate_captions
from hcc.metrics.classification import classification_report, topk_accuracy
from hcc.models.hcc_model import HCCModel, save_stage1, save_stage2
from hcc.utils import write_json

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **kw):
        return x

# Các thí nghiệm đối chứng giai đoạn 2 (mô tả chi tiết trong DESIGN.md)
EXPERIMENTS = {
    "A": dict(use_cat=False, use_obj=False, unfreeze_last_n=0, alpha=0.0),   # chỉ ảnh, không điều kiện nhãn
    "B": dict(use_cat=True, use_obj=False, unfreeze_last_n=0, alpha=0.0),    # + Level 1
    "C": dict(use_cat=True, use_obj=True, unfreeze_last_n=0, alpha=0.0),     # + Level 1 + Level 2
    "D": dict(use_cat=True, use_obj=True, unfreeze_last_n=2, alpha=0.5),     # + loss phụ trợ, mở 2 khối CLIP cuối
    "E": dict(use_cat=True, use_obj=True, unfreeze_last_n=2, alpha=0.0),     # D bỏ L_aux (tách tác động của aux loss)
}


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


class Amp:
    def __init__(self, mode: str, device: torch.device):
        if mode == "auto":
            mode = "fp16" if device.type == "cuda" else "off"
        self.device_type = device.type
        self.enabled = mode in ("fp16", "bf16") and device.type == "cuda"
        self.dtype = torch.float16 if mode == "fp16" else torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.enabled and mode == "fp16")

    def autocast(self):
        return torch.autocast(device_type=self.device_type, dtype=self.dtype, enabled=self.enabled)

    def step(self, loss: torch.Tensor, optimizer, params: list, clip: float) -> None:
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            if clip:
                nn.utils.clip_grad_norm_(params, clip)
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(params, clip)
            optimizer.step()


class LRSchedule:
    """Warmup tuyến tính + cosine; mỗi nhóm có thể có `start_epoch` (lr = 0 trước epoch đó)."""

    def __init__(self, optimizer, total_steps: int, warmup_steps: int, min_ratio: float = 0.02):
        self.opt, self.total, self.warm, self.min_ratio = optimizer, max(1, total_steps), warmup_steps, min_ratio
        for g in optimizer.param_groups:
            g.setdefault("base_lr", g["lr"])
            g.setdefault("start_epoch", 0)

    def factor(self, step: int) -> float:
        if step < self.warm:
            return (step + 1) / max(1, self.warm)
        prog = min(1.0, (step - self.warm) / max(1, self.total - self.warm))
        return self.min_ratio + (1 - self.min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    def apply(self, step: int, epoch: int) -> None:
        f = self.factor(step)
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * f if epoch >= g["start_epoch"] else 0.0


def module_groups(module: nn.Module, lr: float, wd: float, name: str, role: str, start_epoch: int = 0) -> list[dict]:
    decay = [p for p in module.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay = [p for p in module.parameters() if p.requires_grad and p.ndim < 2]
    out = []
    if decay:
        out.append({"params": decay, "lr": lr, "weight_decay": wd, "name": f"{name}_decay", "role": role,
                    "start_epoch": start_epoch})
    if nodecay:
        out.append({"params": nodecay, "lr": lr, "weight_decay": 0.0, "name": f"{name}_nodecay", "role": role,
                    "start_epoch": start_epoch})
    return out


def _trainable(model: nn.Module) -> list:
    return [p for p in model.parameters() if p.requires_grad]


# ====================================================================== đánh giá giai đoạn 1
@torch.no_grad()
def evaluate_stage1(model: HCCModel, loader, device, amp: Amp, lam: float = 1.0) -> tuple[dict, dict]:
    model.eval()
    tax = model.taxonomy
    rows = {k: [] for k in ("gt_cat", "gt_obj", "cat_head", "obj_joint", "cat_joint", "obj_topdown", "obj_flat")}
    joint_all, loss_sum, n = [], 0.0, 0
    for batch in tqdm(loader, desc="eval-s1", leave=False):
        x = batch["image"].to(device, non_blocking=True)
        cat, obj = batch["cat"].to(device), batch["obj"].to(device)
        with amp.autocast():
            loss, _, (cl, ol) = model.stage1_loss(x, cat, obj, lam)
        loss_sum += float(loss) * len(cat)
        n += len(cat)
        cl, ol = cl.float(), ol.float()
        dj = model.classifier.decode(cl, ol, "joint")
        rows["gt_cat"].append(cat.cpu()); rows["gt_obj"].append(obj.cpu())
        rows["cat_head"].append(cl.argmax(-1).cpu())
        rows["obj_joint"].append(dj["obj"].cpu()); rows["cat_joint"].append(dj["cat"].cpu())
        rows["obj_topdown"].append(model.classifier.decode(cl, ol, "topdown")["obj"].cpu())
        rows["obj_flat"].append(ol.argmax(-1).cpu())
        joint_all.append(dj["joint_logp"].cpu())
    r = {k: torch.cat(v).numpy() for k, v in rows.items()}
    joint = torch.cat(joint_all).numpy()
    rc = classification_report(r["gt_cat"], r["cat_head"], tax.n_cat, tax.category_display)
    ro = classification_report(r["gt_obj"], r["obj_joint"], tax.n_obj, [o["display"] for o in tax.objects])
    cat_ok = r["cat_head"] == r["gt_cat"]
    flat_cat_of_obj = np.array(tax.obj2cat)[r["obj_flat"]]
    metrics = {
        "val_loss": loss_sum / max(1, n), "n": n,
        "cat_acc": rc["accuracy"], "cat_macro_precision": rc["macro_precision"],
        "cat_macro_recall": rc["macro_recall"], "cat_macro_f1": rc["macro_f1"],
        "obj_acc": ro["accuracy"], "obj_macro_f1": ro["macro_f1"],
        "obj_top5": topk_accuracy(joint, r["gt_obj"], 5),
        "cat_acc_from_joint": float((r["cat_joint"] == r["gt_cat"]).mean()),
        "obj_acc_topdown": float((r["obj_topdown"] == r["gt_obj"]).mean()),
        "obj_acc_flat": float((r["obj_flat"] == r["gt_obj"]).mean()),
        "obj_acc_given_cat_correct": float((r["obj_joint"][cat_ok] == r["gt_obj"][cat_ok]).mean()) if cat_ok.any() else 0.0,
        "flat_hierarchy_consistency": float((flat_cat_of_obj == r["cat_head"]).mean()),
    }
    return metrics, {"arrays": r, "cat_report": rc, "obj_report": ro}


# ====================================================================== huấn luyện giai đoạn 1
def train_stage1(model: HCCModel, train_loader, val_loader, args: dict, out_dir: str | Path, device, log) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp = Amp(args["amp"], device)
    model.to(device)
    n_unf, lp = args["unfreeze_last_n"], args["lp_epochs"]
    model.backbone.unfreeze_last_n(n_unf)
    groups = module_groups(model.classifier, args["lr_head"], args["wd_head"], "heads", "head")
    for g in model.backbone.param_groups(n_unf, args["lr_enc"], args["layer_decay"], args["wd_enc"]):
        g["start_epoch"] = lp
        groups.append(g)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    steps = len(train_loader)
    sched = LRSchedule(opt, args["epochs"] * steps, int(args["warmup_epochs"] * steps))
    params = _trainable(model)
    log(f"Giai đoạn 1: {sum(p.numel() for p in params)/1e6:.2f}M tham số huấn luyện "
        f"(mở {n_unf} khối CLIP cuối, linear-probe {lp} epoch đầu)")

    start_epoch, best, bad, history = 0, -1.0, 0, []
    last = out_dir / "last.pt"
    if args.get("resume") and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.backbone.load_state_dict(ck["backbone"]); model.classifier.load_state_dict(ck["classifier"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best, bad, history = ck["epoch"] + 1, ck["best"], ck["bad"], ck["history"]
        log(f"Resume từ epoch {start_epoch}, best={best:.4f}")

    gstep = start_epoch * steps
    for epoch in range(start_epoch, args["epochs"]):
        model.train()
        enc_on = n_unf > 0 and epoch >= lp
        model.backbone.grad_enabled = enc_on
        if not enc_on:
            model.backbone.eval()
        run, cnt = {"loss": 0.0, "loss_cat": 0.0, "loss_obj": 0.0}, 0
        for batch in tqdm(train_loader, desc=f"s1 ep{epoch}", leave=False):
            sched.apply(gstep, epoch)
            x = batch["image"].to(device, non_blocking=True)
            cat, obj = batch["cat"].to(device), batch["obj"].to(device)
            opt.zero_grad(set_to_none=True)
            with amp.autocast():
                loss, st, _ = model.stage1_loss(x, cat, obj, args["lam"], args["label_smoothing"], args["obj_mode"])
            amp.step(loss, opt, params, args["grad_clip"])
            gstep += 1
            run["loss"] += float(loss); run["loss_cat"] += st["loss_cat"]; run["loss_obj"] += st["loss_obj"]; cnt += 1
        metrics, _ = evaluate_stage1(model, val_loader, device, amp, args["lam"])
        rec = {"epoch": epoch, **{f"train_{k}": v / max(1, cnt) for k, v in run.items()}, **metrics}
        history.append(rec)
        score = metrics["obj_macro_f1"]
        improved = score > best
        if improved:
            best, bad = score, 0
            save_stage1(out_dir, model, args, metrics, epoch, "best.pt")
        else:
            bad += 1
        torch.save({"backbone": model.backbone.state_dict(), "classifier": model.classifier.state_dict(),
                    "optimizer": opt.state_dict(), "epoch": epoch, "best": best, "bad": bad, "history": history}, last)
        write_json(history, out_dir / "history.json")
        log(f"[S1 ep{epoch}] train_loss={rec['train_loss']:.3f} | val cat_acc={metrics['cat_acc']:.3f} "
            f"cat_F1={metrics['cat_macro_f1']:.3f} obj_acc={metrics['obj_acc']:.3f} obj_F1={metrics['obj_macro_f1']:.3f}"
            f"{'  *best*' if improved else ''}", **rec)
        if bad >= args["patience"]:
            log(f"Early stopping (không cải thiện {bad} epoch).")
            break
    return history


# ====================================================================== giai đoạn 2
@torch.no_grad()
def evaluate_stage2_loss(model: HCCModel, loader, device, amp: Amp, pad_id: int = 0) -> dict:
    """Loss caption có điều kiện nhãn THẬT (teacher forcing) + độ chính xác phân loại (theo dõi quên)."""
    model.eval()
    loss_sum, tok_sum, c_ok, o_ok, n = 0.0, 0, 0, 0, 0
    for batch in tqdm(loader, desc="eval-s2", leave=False):
        x = batch["image"].to(device, non_blocking=True)
        cat, obj = batch["cat"].to(device), batch["obj"].to(device)
        tin, tgt = batch["tokens_in"].to(device), batch["targets"].to(device)
        with amp.autocast():
            feats, cl, ol = model.features(x)
            c, o = model.select_condition(cl, ol, cat, obj, "gt")
            logits = model.decoder(tin, model.conditioner(feats["tokens"], feats["image_embeds"], c, o))
        l = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1),
                                        ignore_index=pad_id, reduction="sum")
        ntok = int((tgt != pad_id).sum())
        loss_sum += float(l); tok_sum += ntok
        dec = model.classifier.decode(cl.float(), ol.float(), "joint")
        c_ok += int((cl.argmax(-1) == cat).sum()); o_ok += int((dec["obj"] == obj).sum()); n += len(cat)
    return {"val_loss": loss_sum / max(1, tok_sum), "val_ppl": math.exp(min(20, loss_sum / max(1, tok_sum))),
            "val_cat_acc": c_ok / max(1, n), "val_obj_acc": o_ok / max(1, n), "n": n}


def train_stage2(model: HCCModel, train_loader, val_loader, args: dict, out_dir: str | Path, device, log,
                 pad_id: int = 0) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    amp = Amp(args["amp"], device)
    model.to(device)
    unf, alpha = args["unfreeze_last_n"], args["alpha"]
    model.backbone.unfreeze_last_n(unf)
    heads_train = unf > 0 and alpha > 0
    for p in model.classifier.parameters():
        p.requires_grad = heads_train
    groups = module_groups(model.decoder, args["lr_dec"], args["wd"], "decoder", "decoder")
    groups += module_groups(model.conditioner, args["lr_dec"], args["wd"], "cond", "decoder")
    for g in model.backbone.param_groups(unf, args["lr_enc"], args["layer_decay"], args["wd"]):
        groups.append(g)
    if heads_train:
        groups += module_groups(model.classifier, args["lr_head"], args["wd"], "heads", "head")
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))
    steps = len(train_loader)
    sched = LRSchedule(opt, args["epochs"] * steps, int(args["warmup_epochs"] * steps))
    params = _trainable(model)
    log(f"Giai đoạn 2 [{args.get('exp', '?')}]: {sum(p.numel() for p in params)/1e6:.2f}M tham số huấn luyện | "
        f"use_cat={model.cfg.use_cat} use_obj={model.cfg.use_obj} unfreeze={unf} alpha={alpha} "
        f"cond_source={args['cond_source']}")

    start_epoch, best, bad, history = 0, float("inf"), 0, []
    last = out_dir / "last.pt"
    if args.get("resume") and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start_epoch, best, bad, history = ck["epoch"] + 1, ck["best"], ck["bad"], ck["history"]
        log(f"Resume từ epoch {start_epoch}, best val_loss={best:.4f}")

    gstep = start_epoch * steps
    for epoch in range(start_epoch, args["epochs"]):
        model.train()
        model.backbone.grad_enabled = unf > 0
        if unf == 0:
            model.backbone.eval()
        if not heads_train:
            model.classifier.eval()
        run, cnt = {"loss": 0.0, "loss_caption": 0.0, "loss_aux": 0.0}, 0
        for batch in tqdm(train_loader, desc=f"s2 ep{epoch}", leave=False):
            sched.apply(gstep, epoch)
            x = batch["image"].to(device, non_blocking=True)
            cat, obj = batch["cat"].to(device), batch["obj"].to(device)
            tin, tgt = batch["tokens_in"].to(device), batch["targets"].to(device)
            opt.zero_grad(set_to_none=True)
            with amp.autocast():
                loss, st = model.stage2_loss(
                    x, tin, tgt, cat, obj, cond_source=args["cond_source"], decode=args["decode"],
                    p_pred=args["p_pred"], noise_prob=args["noise_prob"], null_prob=args["null_prob"],
                    alpha=alpha, lam=args["lam"], cls_label_smoothing=args["cls_label_smoothing"],
                    cap_label_smoothing=args["cap_label_smoothing"], pad_id=pad_id)
            amp.step(loss, opt, params, args["grad_clip"])
            gstep += 1
            run["loss"] += float(loss); run["loss_caption"] += st["loss_caption"]
            run["loss_aux"] += st.get("loss_aux", 0.0); cnt += 1
        metrics = evaluate_stage2_loss(model, val_loader, device, amp, pad_id)
        rec = {"epoch": epoch, **{f"train_{k}": v / max(1, cnt) for k, v in run.items()}, **metrics}
        history.append(rec)
        improved = metrics["val_loss"] < best
        if improved:
            best, bad = metrics["val_loss"], 0
            save_stage2(out_dir / "best.pt", model, args, metrics, epoch)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                    "best": best, "bad": bad, "history": history}, last)
        write_json(history, out_dir / "history.json")
        log(f"[S2 ep{epoch}] train_cap={rec['train_loss_caption']:.3f} aux={rec['train_loss_aux']:.3f} | "
            f"val_loss={metrics['val_loss']:.3f} ppl={metrics['val_ppl']:.1f} cat_acc={metrics['val_cat_acc']:.3f} "
            f"obj_acc={metrics['val_obj_acc']:.3f}{'  *best*' if improved else ''}", **rec)
        if bad >= args["patience"]:
            log(f"Early stopping (không cải thiện {bad} epoch).")
            break
    return history


# ====================================================================== đánh giá captioning
@torch.no_grad()
def evaluate_captioning(model: HCCModel, loader, tokenizer, device, amp: Amp, *, cond_source: str = "pred",
                        decode: str = "joint", gen_kwargs: dict | None = None, max_batches: int | None = None,
                        use_bertscore: bool = False, bert_kwargs: dict | None = None) -> tuple[dict, list[dict]]:
    """Sinh caption trên loader (dataset đã cố định `fixed_type`) và tính metric.

    cond_source="gt" : điều kiện bằng nhãn Level 1/2 THẬT  -> trần chất lượng nếu phân loại hoàn hảo.
    cond_source="pred": điều kiện bằng nhãn DỰ ĐOÁN       -> chất lượng thực tế khi triển khai.
    Hiệu số giữa hai chế độ đo ảnh hưởng của sai số phân loại lên chất lượng caption.
    """
    model.eval()
    tax = model.taxonomy
    ds = loader.dataset
    specials = tuple([tokenizer.unk_id, tokenizer.bos_id, *tokenizer.type_ids.values()])
    gk = {"max_new_tokens": model.cfg.max_len - 1, "min_new_tokens": 8, "no_repeat_ngram": 3,
          "repetition_penalty": 1.0, **(gen_kwargs or {})}
    rows: list[dict] = []
    for bi, batch in enumerate(tqdm(loader, desc=f"gen[{cond_source}]", leave=False)):
        if max_batches is not None and bi >= max_batches:
            break
        x = batch["image"].to(device, non_blocking=True)
        cat, obj = batch["cat"].to(device), batch["obj"].to(device)
        type_ids = batch["tokens_in"][:, 0].to(device)
        with amp.autocast():
            out = model.generate(x, type_ids, cond_source=cond_source, gt_cat=cat, gt_obj=obj, decode=decode,
                                 eos_id=tokenizer.eos_id, ban_ids=specials, **gk)
        for k, idx in enumerate(batch["idx"].tolist()):
            rec = ds.records[idx]
            ctype = CAPTION_TYPES[int(batch["ctype"][k])]
            rows.append({
                "uid": rec["uid"], "caption_type": ctype, "gt_cat": int(cat[k]), "gt_obj": int(obj[k]),
                "pred_cat": int(out["pred_cat"][k]), "pred_obj": int(out["pred_obj"][k]),
                "pred_conf": float(out["pred_conf"][k]), "hyp": tokenizer.decode(out["ids"][k]),
                "ref": rec["captions"][ctype],
            })
    refs, hyps = [r["ref"] for r in rows], [r["hyp"] for r in rows]
    names = [tax.objects[r["gt_obj"]]["name"] for r in rows]
    res = {"cond_source": cond_source, "decode": decode,
           **evaluate_captions(refs, hyps, names, use_bertscore, bert_kwargs)}
    gt_o, pr_o = np.array([r["gt_obj"] for r in rows]), np.array([r["pred_obj"] for r in rows])
    gt_c, pr_c = np.array([r["gt_cat"] for r in rows]), np.array([r["pred_cat"] for r in rows])
    res["cls_obj_acc"], res["cls_cat_acc"] = float((gt_o == pr_o).mean()), float((np.array(
        [tax.obj2cat[o] for o in pr_o]) == gt_c).mean())
    if cond_source == "pred":   # tách theo việc phân loại đúng/sai -> đo trực tiếp ảnh hưởng của sai số phân loại
        for tag, mask in (("obj_correct", gt_o == pr_o), ("obj_wrong", gt_o != pr_o)):
            if mask.sum() >= 2:
                sub = evaluate_captions([refs[i] for i in np.where(mask)[0]], [hyps[i] for i in np.where(mask)[0]],
                                        [names[i] for i in np.where(mask)[0]])
                res[f"subset_{tag}"] = {"n": int(mask.sum()), **{k: sub[k] for k in
                                        ("BLEU-4", "METEOR_exact", "ROUGE-L", "CIDEr-D", "object_name_mention_rate")}}
    return res, rows
