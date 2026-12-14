"""Checkpoint and random-state helpers for RAViL training."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def compact_state(model):
    state = model.state_dict()
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    # Buffers are state even though they do not have gradients (notably BN).
    keep.update(n for n, _ in model.named_buffers() if n in state)
    result = {n: t for n, t in state.items() if n in keep}
    if keep != set(result):
        raise RuntimeError("Checkpoint state coverage mismatch")
    return result


def checked_load(model, state):
    state = normalize_state_keys(state)
    required = set(compact_state(model))
    missing = required - set(state)
    if missing:
        raise RuntimeError(f"Required trainable/buffer state missing: {sorted(missing)}")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {result.unexpected_keys}")
    return result


def normalize_state_keys(state):
    """Map published checkpoint keys to the module names used by this package."""
    prefixes = {
        "seg_proj.": "segmentation_projection.",
        "proj_full.": "full_resolution_projection.",
        "proj_merged.": "merged_token_projection.",
        "combine_decode_proj.": "dense_feature_projection.",
        "change_fuse.": "temporal_fusion.",
        "dynamic_rule_modulator.": "rule_field_modulation.",
    }
    unused_shapes = {
        "change_fuse_low.0.weight": (256, 512),
        "change_fuse_low.0.bias": (256,),
        "change_fuse_low.2.weight": (256, 256),
        "change_fuse_low.2.bias": (256,),
    }
    result = {}
    for key, value in state.items():
        if key in unused_shapes:
            if tuple(value.shape) != unused_shapes[key]:
                raise ValueError(f"Unexpected tensor shape for {key}")
            continue
        for old, new in prefixes.items():
            if key.startswith(old):
                key = new + key[len(old) :]
                break
        key = key.replace(
            "rule_field_modulation.context_controller.", "rule_field_modulation.film_controller."
        )
        if key in result:
            raise ValueError(f"Duplicate checkpoint key: {key}")
        result[key] = value
    return result


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def atomic_checkpoint(checkpoint, path, model):
    path = Path(path)
    tmp = path.with_name(path.name + ".writing")
    if tmp.exists():
        raise RuntimeError(f"Unresolved previous checkpoint write: {tmp}")
    torch.save(checkpoint, tmp)
    check = torch.load(tmp, map_location="cpu", mmap=True, weights_only=False)
    saved = check["model_state_dict"]
    expected = compact_state(model)
    if set(saved) != set(expected):
        raise RuntimeError("Serialized checkpoint coverage mismatch")
    for name, value in model.named_buffers():
        if name in expected and not torch.equal(saved[name], value.detach().cpu()):
            raise RuntimeError(f"Serialized buffer changed: {name}")
    del check, saved
    os.replace(tmp, path)
