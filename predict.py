"""Predict a rule-conditioned mask from a bi-temporal pair, instruction, and rule mask."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from configuration import load_config
from data.dataset import SAM_MEAN, SAM_STD
from data.rule_geometry import build_rule_field_planes


def prepare_inputs(cfg, processor, t1_path, t2_path, field_path, instruction):
    t1 = Image.open(t1_path).convert("RGB")
    t2 = Image.open(t2_path).convert("RGB")
    field_image = Image.open(field_path).convert("L")
    if t1.size != (512, 512) or t2.size != t1.size or field_image.size != t1.size:
        raise ValueError("Provide co-registered 512x512 T1/T2 tiles and a same-sized rule mask")
    conv = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": t1},
                {"type": "image", "image": t2},
                {"type": "text", "text": instruction},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "The change detection result is [SEG]."}],
        },
    ]
    inputs = processor.apply_chat_template(
        [conv],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    size = cfg["data"].get("sam_image_size", 1024)
    arr = np.array(t2.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    sam = (torch.from_numpy(arr).permute(2, 0, 1) - SAM_MEAN) / SAM_STD
    raw = np.array(field_image)
    if not set(np.unique(raw)).issubset({0, 255}):
        raise ValueError("Rule masks must use binary 0/255 encoding")
    fields = torch.from_numpy(
        build_rule_field_planes(
            (raw > 127).astype(np.float32),
            metric_mode=cfg["data"].get("rule_metric_mode", "distance"),
            gaussian_sigma=cfg["data"].get("rule_gaussian_sigma", 12.0),
            backend=cfg["data"]["rule_backend"],
        )
    )
    mask_size = cfg["data"].get("mask_size", 512)
    if fields.shape[-1] != mask_size:
        fields = F.interpolate(
            fields[None], size=(mask_size, mask_size), mode="bilinear", align_corners=False
        )[0]
    out = {
        k: inputs.get(k) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
    }
    if "mm_token_type_ids" in inputs:
        out["mm_token_type_ids"] = inputs["mm_token_type_ids"]
    out.update(t2_images=sam[None], rule_fields=fields[None])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "t1", "t2", "rule-mask", "instruction", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--threshold", required=True, type=float)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists() or output.suffix.lower() != ".png":
        p.error("Choose a new .png output path")
    from transformers import AutoProcessor

    from evaluation_support import load_model

    cfg = load_config(a.config, a.seed)
    processor = AutoProcessor.from_pretrained(cfg["model"]["qwen_model_name"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Loading registers [SEG] and restores its trained embedding before tokenization.
    model = load_model(cfg, a.checkpoint, device, processor).eval()
    batch = prepare_inputs(cfg, processor, a.t1, a.t2, a.rule_mask, a.instruction)
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    with (
        torch.inference_mode(),
        torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        result = model(**batch)
    if result.mask_logits is None:
        raise RuntimeError("RAViL produced no mask logits")
    mask = (result.mask_logits[0, 0].float().cpu().numpy() > a.threshold).astype(np.uint8) * 255
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(output)
    print(f"Saved {output} (logit threshold {a.threshold})")


if __name__ == "__main__":
    main()
