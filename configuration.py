"""Configuration and dataset-specific preprocessing for RAViL."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path, seed=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if seed is not None:
        cfg["seed"] = seed
    cfg["data"]["rule_backend"] = cfg["data"]["rule_backends"].get(
        cfg["seed"], cfg["data"]["rule_backend"]
    )
    for section, keys in {
        "model": ("qwen_model_name", "sam2_path", "sam2_ckpt"),
        "data": ("jsonl_path",),
    }.items():
        for key in keys:
            value = Path(cfg[section][key])
            if not value.is_absolute():
                cfg[section][key] = str(ROOT / value)
    return cfg
