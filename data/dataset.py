"""RuleCD image pairs, instructions, rule fields, and target masks."""

from __future__ import annotations

import json
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from .rule_geometry import build_rule_field_planes

SAM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
SAM_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class RuleCDDataset(Dataset):
    """Rule-guided semantic change detection dataset."""

    def __init__(
        self,
        jsonl_path: str,
        split: Optional[str] = None,
        sam_image_size: int = 1024,
        mask_size: int = 512,
        max_samples: Optional[int] = None,
        use_rule_mask: bool = True,
        rule_metric_mode: str = "distance",
        rule_gaussian_sigma: float = 12.0,
        rule_backend: str = "opencv",
    ):
        self.use_rule_mask = use_rule_mask
        self.sam_image_size = sam_image_size
        self.mask_size = mask_size
        self.rule_metric_mode = rule_metric_mode
        self.rule_gaussian_sigma = rule_gaussian_sigma
        self.rule_backend = rule_backend

        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if split and entry.get("split") != split:
                    continue
                self.samples.append(entry)
                if max_samples and len(self.samples) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: str) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _load_mask(self, path: str) -> torch.Tensor:
        mask = np.array(Image.open(path).convert("L"))
        mask = (mask > 127).astype(np.float32)
        t = torch.from_numpy(mask).unsqueeze(0)  # [1, H, W]
        if self.mask_size and t.shape[-1] != self.mask_size:
            t = F.interpolate(
                t.unsqueeze(0),
                size=(self.mask_size, self.mask_size),
                mode="nearest",
            ).squeeze(0)
        return t

    def _load_rule_fields(self, path: str) -> torch.Tensor:
        mask = np.array(Image.open(path).convert("L"))
        mask = (mask > 127).astype(np.float32)
        planes = build_rule_field_planes(
            mask,
            metric_mode=self.rule_metric_mode,
            gaussian_sigma=self.rule_gaussian_sigma,
            backend=self.rule_backend,
        )
        t = torch.from_numpy(planes)
        if self.mask_size and t.shape[-1] != self.mask_size:
            t = F.interpolate(
                t.unsqueeze(0),
                size=(self.mask_size, self.mask_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return t

    def _prepare_sam_image(self, img: Image.Image) -> torch.Tensor:
        img_resized = img.resize(
            (self.sam_image_size, self.sam_image_size),
            Image.BILINEAR,
        )
        arr = np.array(img_resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # [3, H, W]
        return (tensor - SAM_MEAN) / SAM_STD

    def _build_conversation(self, instruction: str) -> list[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "t1_placeholder"},
                    {"type": "image", "image": "t2_placeholder"},
                    {"type": "text", "text": instruction},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "The change detection result is [SEG]."},
                ],
            },
        ]

    def __getitem__(self, idx: int) -> dict:
        entry = self.samples[idx]

        t1_img = self._load_image(entry["t1_image"])
        t2_img = self._load_image(entry["t2_image"])
        gt_mask = self._load_mask(entry["gt_mask"])
        t2_sam = self._prepare_sam_image(t2_img)

        conv = self._build_conversation(entry["instruction"])

        result = {
            "id": entry["id"],
            "t1_image": t1_img,
            "t2_image": t2_img,
            "t2_sam": t2_sam,
            "gt_mask": gt_mask,
            "conversation": conv,
        }

        if self.use_rule_mask:
            result["rule_fields"] = self._load_rule_fields(entry["rule_mask"])
        return result


def collate_fn(batch: list[dict], processor, mask_labels: bool = True) -> dict:
    """Custom collate that applies Qwen3-VL processor for tokenisation.

    Args:
        mask_labels: If True, only compute CE loss on assistant response tokens
            by setting non-response labels to -100.
    """
    conversations = []
    t2_sam_list = []
    gt_masks = []
    rule_fields_list = []
    sample_ids = []

    for sample in batch:
        conv = sample["conversation"]
        img_items = [c for c in conv[0]["content"] if c.get("type") == "image"]
        img_items[0]["image"] = sample["t1_image"]
        img_items[1]["image"] = sample["t2_image"]
        conversations.append(conv)
        t2_sam_list.append(sample["t2_sam"])
        gt_masks.append(sample["gt_mask"])
        if "rule_fields" in sample:
            rf = sample["rule_fields"]
            rule_fields_list.append(rf)
        sample_ids.append(sample.get("id", ""))

    inputs = processor.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )

    out = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs.get("attention_mask"),
        "pixel_values": inputs.get("pixel_values"),
        "image_grid_thw": inputs.get("image_grid_thw"),
        "t2_images": torch.stack(t2_sam_list),
        "gt_masks": torch.stack(gt_masks),
        "sample_ids": sample_ids,
    }

    if "mm_token_type_ids" in inputs:
        out["mm_token_type_ids"] = inputs["mm_token_type_ids"]

    if mask_labels:
        labels = inputs["input_ids"].clone()

        if mask_labels:
            prompt_convs = [
                [msg for msg in conv if msg["role"] != "assistant"] for conv in conversations
            ]
            prompt_inputs = processor.apply_chat_template(
                prompt_convs,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding="longest",
            )
            attn = inputs["attention_mask"]
            for i in range(labels.shape[0]):
                prompt_len = prompt_inputs["attention_mask"][i].sum().item()
                content_positions = (attn[i] == 1).nonzero(as_tuple=False)
                content_start = content_positions[0].item() if len(content_positions) > 0 else 0
                labels[i, : content_start + prompt_len] = -100
            labels[attn == 0] = -100

        out["labels"] = labels

    if rule_fields_list:
        out["rule_fields"] = torch.stack(rule_fields_list)

    return out
