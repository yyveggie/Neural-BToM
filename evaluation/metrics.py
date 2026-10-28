from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("neural_btom.evaluation")


def encode_labels(y_true, y_pred, labels=None):
    order: List[Any] = list(labels) if labels is not None else []
    known = set(order)
    extra = sorted({v for v in list(y_true) + list(y_pred) if v not in known}, key=str)
    order.extend(extra)
    index = {label: i for i, label in enumerate(order)}
    true_codes = np.array([index[v] for v in y_true], dtype=np.int64)
    pred_codes = np.array([index[v] for v in y_pred], dtype=np.int64)
    return true_codes, pred_codes, order


def confusion_matrix(true_codes, pred_codes, n_labels):
    flat = np.asarray(true_codes, dtype=np.int64) * n_labels + np.asarray(pred_codes, dtype=np.int64)
    return np.bincount(flat, minlength=n_labels * n_labels).reshape(n_labels, n_labels)


def mcc_from_confusion(cm):
    cm = np.asarray(cm, dtype=float)
    t = cm.sum(axis=1)
    p = cm.sum(axis=0)
    s = cm.sum()
    numerator = np.trace(cm) * s - float(np.dot(t, p))
    denominator = np.sqrt((s * s - float(np.dot(p, p))) * (s * s - float(np.dot(t, t))))
    return float(numerator / denominator) if denominator > 0 else 0.0


def binary_f1_from_confusion(cm, positive_index):
    cm = np.asarray(cm, dtype=float)
    tp = cm[positive_index, positive_index]
    fp = cm[:, positive_index].sum() - tp
    fn = cm[positive_index, :].sum() - tp
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator > 0 else 0.0


def balanced_accuracy_from_confusion(cm):
    cm = np.asarray(cm, dtype=float)
    support = cm.sum(axis=1)
    present = support > 0
    if not present.any():
        return float("nan")
    return float(np.mean(np.diag(cm)[present] / support[present]))


def macro_f1_from_confusion(cm, label_mask=None):
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    active = (cm.sum(axis=0) + cm.sum(axis=1)) > 0
    if label_mask is not None:
        active = active & np.asarray(label_mask, dtype=bool)
    if not active.any():
        return float("nan")
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return float(np.mean(f1[active]))


def accuracy(y_true, y_pred):
    y_true, y_pred = list(y_true), list(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    if not y_true:
        return float("nan")
    return float(np.mean([a == b for a, b in zip(y_true, y_pred)]))


def binary_f1(y_true, y_pred, positive="UP"):
    true_codes, pred_codes, order = encode_labels(y_true, y_pred, [positive])
    return binary_f1_from_confusion(confusion_matrix(true_codes, pred_codes, len(order)), 0)


def mcc(y_true, y_pred, labels=None):
    true_codes, pred_codes, order = encode_labels(y_true, y_pred, labels)
    return mcc_from_confusion(confusion_matrix(true_codes, pred_codes, len(order)))


def balanced_accuracy(y_true, y_pred):
    true_codes, pred_codes, order = encode_labels(y_true, y_pred)
    return balanced_accuracy_from_confusion(confusion_matrix(true_codes, pred_codes, len(order)))


def macro_f1(y_true, y_pred, labels=None):
    true_codes, pred_codes, order = encode_labels(y_true, y_pred, labels)
    mask = None
    if labels is not None:
        allowed = set(labels)
        mask = np.array([label in allowed for label in order], dtype=bool)
    return macro_f1_from_confusion(confusion_matrix(true_codes, pred_codes, len(order)), mask)


def top_k_hits(distributions, y_true, k=3, label_order=None):
    hits = np.zeros(len(y_true), dtype=bool)
    for i, (dist, truth) in enumerate(zip(distributions, y_true)):
        candidates = list(label_order) if label_order is not None else list(dist.keys())
        ranked = sorted(range(len(candidates)),
                        key=lambda j: (-float(dist.get(candidates[j], 0.0)), j))
        hits[i] = truth in {candidates[j] for j in ranked[:k]}
    return hits


def top_k_accuracy(distributions, y_true, k=3, label_order=None):
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(top_k_hits(distributions, y_true, k, label_order)))


def _bin_statistics(confidences, correct, n_bins):
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    if conf.shape != corr.shape:
        raise ValueError("confidences and correct differ in length")
    if conf.size and (np.any(conf < -1e-12) or np.any(conf > 1 + 1e-12)):
        raise ValueError("confidences must lie in [0, 1]")
    index = np.clip(np.floor(conf * n_bins).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(index, minlength=n_bins).astype(float)
    conf_sum = np.bincount(index, weights=conf, minlength=n_bins)
    correct_sum = np.bincount(index, weights=corr, minlength=n_bins)
    return counts, conf_sum, correct_sum


def expected_calibration_error(confidences, correct, n_bins=10):
    counts, conf_sum, correct_sum = _bin_statistics(confidences, correct, n_bins)
    n = counts.sum()
    if n == 0:
        return float("nan")
    return float(np.abs(correct_sum - conf_sum).sum() / n)


def reliability_bins(confidences, correct, n_bins=10):
    counts, conf_sum, correct_sum = _bin_statistics(confidences, correct, n_bins)
    bins = []
    for b in range(n_bins):
        count = int(counts[b])
        mean_conf = float(conf_sum[b] / count) if count else None
        acc = float(correct_sum[b] / count) if count else None
        bins.append({"lower": b / n_bins, "upper": (b + 1) / n_bins, "count": count,
                     "mean_confidence": mean_conf, "accuracy": acc,
                     "gap": abs(acc - mean_conf) if count else None})
    return bins


def reliability_gap(confidences, correct, n_bins=10, min_count=20):
    best: Tuple[Optional[float], Optional[float]] = (None, None)
    for entry in reliability_bins(confidences, correct, n_bins):
        if entry["count"] >= min_count and (best[0] is None or entry["gap"] > best[0]):
            best = (entry["gap"], entry["mean_confidence"])
    return best


def summarize(y_true, y_pred, confidences,
              distributions=None, *, domain="finance",
              positive="UP", labels=None, n_bins=10,
              top_k=3):
    correct = [a == b for a, b in zip(y_true, y_pred)]
    out: Dict[str, float] = {
        "n": float(len(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "mcc": mcc(y_true, y_pred, labels),
        "ece": expected_calibration_error(confidences, correct, n_bins),
    }
    if domain == "finance":
        out["f1"] = binary_f1(y_true, y_pred, positive)
    else:
        out["balanced_accuracy"] = balanced_accuracy(y_true, y_pred)
        out["macro_f1"] = macro_f1(y_true, y_pred, labels)
        if distributions is not None:
            out["top%d_accuracy" % top_k] = top_k_accuracy(distributions, y_true, top_k, labels)
    return out
