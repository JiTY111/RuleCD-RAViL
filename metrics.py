"""Pixel-count metrics shared by the RAViL main experiments."""

from __future__ import annotations

import numpy as np


def summarize_ntq(samples: list[dict]) -> dict:
    """Pixel FPR and query-level exact-empty rate; rates are fractions, not percent."""
    empty = [s for s in samples if s["tp"] + s["fn"] == 0]
    if not empty:
        return {"num_queries": 0, "FPR": None, "exact_empty_rate": None}
    fp = sum(s["fp"] for s in empty)
    tn = sum(s["tn"] for s in empty)
    return {
        "num_queries": len(empty),
        "FPR": fp / (fp + tn + 1e-8),
        "exact_empty_rate": sum(s["fp"] == 0 for s in empty) / len(empty),
    }


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    """Full metric suite for a single binary mask pair.

    Returns dict with:
      tp, fp, fn, tn          — raw counts (for global aggregation)
      iou, dice/f1            — change-class region metrics
      no_change_iou           — no-change class IoU
      miou                    — mean(change_iou, no_change_iou)
      precision, recall       — change-class P / R
      specificity             — TN / (TN + FP), aka TNR
      fpr, fnr                — false positive / negative rates
      oa                      — overall pixel accuracy
      kappa                   — Cohen's Kappa
    """
    pred = (pred_mask > 0).astype(bool)
    gt = (gt_mask > 0).astype(bool)

    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())
    N = tp + fp + fn + tn

    eps = 1e-8

    iou = tp / (tp + fp + fn + eps)
    no_change_iou = tn / (tn + fp + fn + eps)
    miou = (iou + no_change_iou) / 2.0

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = dice

    specificity = tn / (tn + fp + eps)
    fpr = fp / (fp + tn + eps)
    fnr = fn / (fn + tp + eps)

    oa = (tp + tn) / (N + eps)

    po = oa
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (N * N + eps)
    kappa = (po - pe) / (1 - pe + eps)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "iou": float(iou),
        "no_change_iou": float(no_change_iou),
        "miou": float(miou),
        "dice": float(dice),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "oa": float(oa),
        "kappa": float(kappa),
    }


def get_rule_type(sample_id: str) -> str:
    """Extract rule type from sample id, e.g. R1_00042 -> R1, neg_00123 -> neg."""
    for prefix in ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "neg"]:
        if sample_id.startswith(prefix):
            return prefix
    return "unknown"


def aggregate_metrics(metrics_list: list[dict]) -> dict:
    """Aggregate per-sample metrics into a summary.

    Unprefixed metrics use pooled pixel counts; 'mean_*' metrics average
    per-sample values.
    """
    if not metrics_list:
        return {}

    eps = 1e-8

    def mean(key):
        return float(np.mean([m[key] for m in metrics_list]))

    tp = sum(m["tp"] for m in metrics_list)
    fp = sum(m["fp"] for m in metrics_list)
    fn = sum(m["fn"] for m in metrics_list)
    tn = sum(m["tn"] for m in metrics_list)
    N = tp + fp + fn + tn

    g_iou = tp / (tp + fp + fn + eps)
    g_no_change_iou = tn / (tn + fp + fn + eps)
    g_miou = (g_iou + g_no_change_iou) / 2.0
    g_precision = tp / (tp + fp + eps)
    g_recall = tp / (tp + fn + eps)
    g_f1 = 2 * g_precision * g_recall / (g_precision + g_recall + eps)
    g_specificity = tn / (tn + fp + eps)
    g_fpr = fp / (fp + tn + eps)
    g_fnr = fn / (fn + tp + eps)
    g_oa = (tp + tn) / (N + eps)
    po = g_oa
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (N * N + eps)
    g_kappa = (po - pe) / (1 - pe + eps)

    return {
        "num_samples": len(metrics_list),
        "Precision": float(g_precision),
        "Recall": float(g_recall),
        "F1": float(g_f1),
        "IoU": float(g_iou),
        "mIoU": float(g_miou),
        "Dice": float(g_f1),
        "OA": float(g_oa),
        "Kappa": float(g_kappa),
        "Specificity": float(g_specificity),
        "FPR": float(g_fpr),
        "FNR": float(g_fnr),
        "mean_Precision": mean("precision"),
        "mean_Recall": mean("recall"),
        "mean_F1": mean("f1"),
        "mean_IoU": mean("iou"),
        "mean_mIoU": mean("miou"),
        "mean_OA": mean("oa"),
        "mean_Kappa": mean("kappa"),
    }
