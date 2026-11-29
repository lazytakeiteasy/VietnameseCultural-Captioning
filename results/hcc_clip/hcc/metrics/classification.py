"""Metric phân loại (numpy thuần, không phụ thuộc sklearn)."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def classification_report(y_true, y_pred, n_classes: int, names: list[str] | None = None) -> dict:
    """Accuracy và macro-P/R/F1.

    Macro được lấy trung bình trên các lớp CÓ mặt trong y_true (support > 0); lớp không có mẫu
    trong tập đánh giá không bị tính là 0 để tránh kéo điểm xuống một cách giả tạo.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, pred_cnt, out=np.zeros_like(tp), where=pred_cnt > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    present = support > 0
    rep = {
        "n": int(len(y_true)),
        "accuracy": float(tp.sum() / max(1, len(y_true))),
        "macro_precision": float(precision[present].mean()) if present.any() else 0.0,
        "macro_recall": float(recall[present].mean()) if present.any() else 0.0,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "n_classes_in_eval": int(present.sum()),
    }
    per_class = []
    for c in range(n_classes):
        if support[c] > 0 or pred_cnt[c] > 0:
            per_class.append({"id": c, "name": names[c] if names else str(c), "support": int(support[c]),
                              "precision": float(precision[c]), "recall": float(recall[c]), "f1": float(f1[c])})
    rep["per_class"] = per_class
    return rep


def topk_accuracy(scores: np.ndarray, y_true, k: int = 5) -> float:
    scores, y_true = np.asarray(scores), np.asarray(y_true)
    k = min(k, scores.shape[1])
    topk = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    return float((topk == y_true[:, None]).any(axis=1).mean())
