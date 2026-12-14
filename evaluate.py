"""Validation-threshold calibration and fixed-threshold test evaluation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from configuration import load_config
from data.dataset import RuleCDDataset, collate_fn
from evaluation_support import (
    dataset_kwargs,
    load_model,
    parse_thresholds,
)
from metrics import aggregate_metrics, compute_metrics, get_rule_type, summarize_ntq


def build_loader(cfg: dict, split: str, processor, batch_size: int, num_workers: int) -> DataLoader:
    dataset = RuleCDDataset(
        cfg["data"]["jsonl_path"],
        split=split,
        sam_image_size=cfg["data"].get("sam_image_size", 1024),
        mask_size=cfg["data"].get("mask_size", 512),
        use_rule_mask=cfg["data"].get("use_rule_mask", True),
        **dataset_kwargs(cfg),
    )
    collate = partial(collate_fn, processor=processor, mask_labels=False)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
    )


def aggregate_by_threshold(
    per_threshold_all: dict[float, list[dict]], per_threshold_rule: dict[float, dict]
) -> dict:
    results = {}
    for thr in per_threshold_all:
        entry = {"overall": aggregate_metrics(per_threshold_all[thr])}
        for rule in sorted(per_threshold_rule[thr]):
            entry[rule] = aggregate_metrics(per_threshold_rule[thr][rule])
        results[str(thr)] = entry
    return results


@torch.no_grad()
def sweep_thresholds(model, loader, device: torch.device, thresholds: list[float]) -> dict:
    model.eval()
    per_threshold_all = {thr: [] for thr in thresholds}
    per_threshold_rule = {thr: defaultdict(list) for thr in thresholds}

    for batch in loader:
        batch_on_device = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        sample_ids = batch.get("sample_ids", [])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(**batch_on_device)
        if output.mask_logits is None:
            raise RuntimeError("RAViL produced no mask logits")

        logits = output.mask_logits.squeeze(1).float().cpu().numpy()
        gt = batch["gt_masks"].squeeze(1).cpu().numpy().astype(np.uint8)
        for thr in thresholds:
            pred = (logits > thr).astype(np.uint8)
            for i in range(pred.shape[0]):
                metrics = compute_metrics(pred[i], gt[i])
                per_threshold_all[thr].append(metrics)
                if i < len(sample_ids):
                    per_threshold_rule[thr][get_rule_type(sample_ids[i])].append(metrics)

    results = aggregate_by_threshold(per_threshold_all, per_threshold_rule)
    best_thr, best_entry = max(
        results.items(),
        key=lambda kv: kv[1].get("overall", {}).get("F1", -1.0),
    )
    return {
        "best_threshold": float(best_thr),
        "best": best_entry,
        "all": results,
    }


@torch.no_grad()
def evaluate_fixed(model, loader, device: torch.device, threshold: float) -> dict:
    model.eval()
    all_metrics: list[dict] = []
    per_rule = defaultdict(list)
    empty_target_metrics: list[dict] = []
    sample_metrics: list[dict] = []
    fallback_index = 0

    for batch in loader:
        batch_on_device = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
        }
        sample_ids = batch.get("sample_ids", [])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(**batch_on_device)
        if output.mask_logits is None:
            raise RuntimeError("RAViL produced no mask logits")

        pred = (output.mask_logits.squeeze(1).float().cpu().numpy() > threshold).astype(np.uint8)
        gt = batch["gt_masks"].squeeze(1).cpu().numpy().astype(np.uint8)
        for i in range(pred.shape[0]):
            metrics = compute_metrics(pred[i], gt[i])
            all_metrics.append(metrics)
            if not gt[i].any():
                empty_target_metrics.append(metrics)
            sample_id = sample_ids[i] if i < len(sample_ids) else f"sample_{fallback_index:06d}"
            rule = get_rule_type(sample_id)
            sample_metrics.append(
                {
                    "id": sample_id,
                    "rule": rule,
                    "tp": metrics["tp"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],
                    "tn": metrics["tn"],
                }
            )
            fallback_index += 1
            if i < len(sample_ids):
                per_rule[rule].append(metrics)

    results = {"overall": aggregate_metrics(all_metrics), "_samples": sample_metrics}
    results["empty_target"] = aggregate_metrics(empty_target_metrics)
    results["ntq"] = summarize_ntq(sample_metrics)
    for rule in sorted(per_rule):
        results[rule] = aggregate_metrics(per_rule[rule])
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--method-name", default=None)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Use an already validation-selected LOGIT threshold; skip the validation sweep",
    )
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--test-split", default="test")
    parser.add_argument(
        "--thresholds",
        default=",".join(f"{(-2.0 + 0.1 * index):.1f}" for index in range(31)),
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("Output exists; choose a new path")

    cfg = load_config(args.config, args.seed)

    thresholds = parse_thresholds(args.thresholds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(cfg["model"]["qwen_model_name"])
    model = load_model(cfg, args.checkpoint, device, processor)

    test_loader = build_loader(cfg, args.test_split, processor, args.batch_size, args.num_workers)
    if len(test_loader.dataset) == 0:
        raise ValueError("Empty test split")
    if args.threshold is None:
        val_loader = build_loader(cfg, args.val_split, processor, args.batch_size, args.num_workers)
        if len(val_loader.dataset) == 0:
            raise ValueError("Empty validation split")
        val = sweep_thresholds(model, val_loader, device, thresholds)
        selected_threshold = float(val["best_threshold"])
    else:
        val = None
        selected_threshold = args.threshold
    test = evaluate_fixed(model, test_loader, device, selected_threshold)

    payload = {
        "protocol": "val_threshold_test_fixed"
        if val
        else "provided_validation_threshold_test_fixed",
        "selection_metric": "val.overall.F1",
        "dataset": args.dataset,
        "method_name": args.method_name,
        "config": str(Path(args.config)),
        "checkpoint": str(Path(args.checkpoint)),
        "val_split": args.val_split,
        "test_split": args.test_split,
        "thresholds": thresholds,
        "selected_threshold": selected_threshold,
        "val": val,
        "test": {
            "threshold": selected_threshold,
            **test,
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        json.dumps(
            {
                "output": str(output),
                "dataset": args.dataset,
                "method_name": args.method_name,
                "selected_threshold": selected_threshold,
                "val_best": val["best"]["overall"] if val else None,
                "test": test["overall"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
