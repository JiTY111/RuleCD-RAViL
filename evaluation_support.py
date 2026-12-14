"""RAViL loading and evaluation configuration."""

import torch

from checkpoint_utils import checked_load
from model.runtime import add_seg_token, build_model, configure_trainable_parameters


def parse_thresholds(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


def load_model(cfg, checkpoint, device, processor):
    model = add_seg_token(build_model(cfg), processor)
    model = configure_trainable_parameters(model, cfg["lora"], cfg["model"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    checked_load(model, state["model_state_dict"])
    del state
    return model.to(device)


def dataset_kwargs(cfg):
    data = cfg["data"]
    return {
        key: data[key]
        for key in ("rule_metric_mode", "rule_gaussian_sigma", "rule_backend")
        if key in data
    }
