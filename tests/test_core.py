"""Small CPU tests for the public interfaces and main experimental settings."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from checkpoint_utils import normalize_state_keys
from configuration import load_config
from data.rule_geometry import build_rule_field_planes
from metrics import aggregate_metrics, compute_metrics, summarize_ntq
from model.losses import dice_loss, focal_bce_loss


@pytest.mark.parametrize("filename", ["hrscd.yaml", "hiucd.yaml"])
@pytest.mark.parametrize("seed", [42, 43, 44])
def test_main_settings(filename, seed):
    c = load_config(ROOT / "configs" / filename, seed)
    t = c["training"]
    assert (t["batch_size"], t["gradient_accumulation_steps"], t["epochs"]) == (4, 16, 30)
    assert (
        t["learning_rate"],
        t["weight_decay"],
        t["warmup_steps"],
        t["early_stopping_patience"],
    ) == (0.0002, 0, 200, 7)
    assert t["betas"] == [0.9, 0.95]
    assert c["checkpoint"]["selection_metric"] == "ciou"
    assert c["loss"] == {"lambda_ce": 1, "lambda_bce": 2, "lambda_dice": 0.5}
    assert (c["lora"]["r"], c["lora"]["alpha"], c["lora"]["dropout"]) == (8, 16, 0.05)
    assert c["data"]["mask_labels"] and c["model"]["use_custom_attn_mask"]


@pytest.mark.parametrize("backend", ["opencv", "scipy"])
def test_fields(backend):
    for mask in [np.zeros((16, 16)), np.ones((16, 16)), np.eye(16)]:
        result = build_rule_field_planes(mask, backend=backend)
        assert result.shape == (2, 16, 16)
        assert np.isfinite(result).all()
        assert np.array_equal(result[0], mask)


def test_losses():
    logits = torch.tensor([[[[-1.0, 2.0], [0.0, 1.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
    p = logits.sigmoid()
    pt = p * target + (1 - p) * (1 - target)
    expected = (-0.25 * (1 - pt) ** 2 * pt.log()).mean()
    torch.testing.assert_close(focal_bce_loss(logits, target), expected)
    expected_dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    torch.testing.assert_close(dice_loss(logits, target).mean(), expected_dice)


def test_release_names_and_references():
    index = json.loads((ROOT / "checkpoints/model_index.json").read_text())
    summary = json.loads((ROOT / "results/main_results.json").read_text())
    runs = {r["id"]: r for r in summary["runs"]}
    for model in index["models"]:
        model_id = f"{model['dataset']}_seed{model['seed']}"
        assert model["id"] == model_id
        assert Path(model["checkpoint"]).parts == (
            "checkpoints",
            model["dataset"],
            f"seed{model['seed']}.pt",
        )
        cfg = load_config(ROOT / model["config"], model["seed"])
        assert cfg["data"]["rule_backend"] == model["rule_backend"]
        record = json.loads((ROOT / model["result"]).read_text())
        assert Path(model["result"]).stem == record["model_id"] == model_id
        assert (
            record["selected_threshold"]
            == model["threshold_logit"]
            == runs[model_id]["threshold_logit"]
        )
        assert record["test"]["threshold"] == model["threshold_logit"]
        assert record["test"]["overall"]["F1"] * 100 == pytest.approx(model["F1_percent"])
        assert runs[model_id]["F1_percent"] == model["F1_percent"]
    for model_id, run in runs.items():
        record = json.loads((ROOT / "results/runs" / f"{model_id}.json").read_text())
        assert record["model_id"] == model_id
        assert record["test"]["overall"]["F1"] * 100 == pytest.approx(run["F1_percent"])
        cfg = load_config(
            ROOT / "configs" / ("hrscd.yaml" if run["dataset"] == "HRSCD" else "hiucd.yaml"),
            run["seed"],
        )
        rows = [
            json.loads(line)
            for line in Path(cfg["data"]["jsonl_path"]).read_text().splitlines()
            if line.strip()
        ]
        assert {x["id"] for x in rows if x["split"] == "test"} == {
            x["id"] for x in record["test"]["_samples"]
        }


def test_metrics():
    mask = np.array([[1, 0], [0, 0]])
    result = aggregate_metrics([compute_metrics(mask, mask)])
    assert result["F1"] == pytest.approx(1)
    assert (
        summarize_ntq([{"tp": 0, "fn": 0, "fp": 0, "tn": 4}, {"tp": 0, "fn": 0, "fp": 1, "tn": 3}])[
            "exact_empty_rate"
        ]
        == 0.5
    )


def test_checkpoint_key_mapping():
    tensor = torch.ones(1)
    assert (
        normalize_state_keys({"seg_proj.0.weight": tensor})["segmentation_projection.0.weight"]
        is tensor
    )
    with pytest.raises(ValueError):
        normalize_state_keys({"change_fuse_low.0.weight": tensor})
    with pytest.raises(ValueError):
        normalize_state_keys(
            {"seg_proj.0.weight": tensor, "segmentation_projection.0.weight": tensor}
        )


@pytest.mark.parametrize("dataset,seed", [("HRSCD", 44), ("Hi-UCD", 42)])
@pytest.mark.parametrize("mode", ["train", "eval", "predict"])
def test_cli(mode, dataset, seed):
    command = [
        sys.executable,
        "-B",
        str(ROOT / "run.py"),
        mode,
        "--dataset",
        dataset,
        "--seed",
        str(seed),
        "--dry-run",
    ]
    if mode != "train":
        command += [
            "--checkpoint",
            str(ROOT / "checkpoints" / dataset / f"seed{seed}.pt"),
            "--checkpoint-threshold",
        ]
    if mode == "predict":
        command += [
            "--t1",
            "t1.png",
            "--t2",
            "t2.png",
            "--rule-mask",
            "rule.png",
            "--instruction",
            "A monitoring rule.",
        ]
    proc = subprocess.run(command, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["argv"]


def test_validation_aggregation():
    from types import SimpleNamespace

    from train_ravil import validate

    class FixedModel(torch.nn.Module):
        def forward(self, **batch):
            return SimpleNamespace(mask_logits=batch["logits"], loss=None)

    batch = {
        "logits": torch.tensor([[[[1.0, -1.0], [-1.0, -1.0]]], [[[-1.0, -1.0], [-1.0, -1.0]]]]),
        "gt_masks": torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]], [[[1.0, 1.0], [1.0, 1.0]]]]),
    }
    _, mean_iou, cumulative_iou = validate(
        FixedModel(), [batch], torch.device("cpu"), torch.float32
    )
    assert mean_iou == pytest.approx(0.5, abs=1e-6)
    assert cumulative_iou == pytest.approx(0.2, abs=1e-6)


def test_training_step_and_checkpoint(tmp_path):
    from types import SimpleNamespace

    from checkpoint_utils import atomic_checkpoint, checked_load, compact_state
    from train_ravil import train_one_epoch

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.register_buffer("counter", torch.ones(1))

        def forward(self, **batch):
            loss = (self.weight - batch["target"]).square().mean()
            return SimpleNamespace(loss=loss, ce_loss=loss, mask_bce_loss=None, mask_dice_loss=None)

    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002, betas=(0.9, 0.95), weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    _, steps = train_one_epoch(
        model,
        [{"target": torch.ones(1)}] * 2,
        optimizer,
        scheduler,
        1,
        {"gradient_accumulation_steps": 2},
        torch.device("cpu"),
        torch.float32,
    )
    assert steps == 1 and model.weight.item() > 0
    target = tmp_path / "test.pt"
    atomic_checkpoint({"model_state_dict": compact_state(model)}, target, model)
    clone = TinyModel()
    checked_load(clone, torch.load(target, weights_only=True)["model_state_dict"])
    assert torch.equal(model.weight, clone.weight)
    assert torch.equal(model.counter, clone.counter)
