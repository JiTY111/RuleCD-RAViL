"""Training implementation for RAViL.

Single-stage training jointly optimizes the language response token and
rule-conditioned mask prediction.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoProcessor, get_cosine_schedule_with_warmup

from checkpoint_utils import atomic_checkpoint, checked_load, compact_state, restore_rng, rng_state
from configuration import load_config
from model.runtime import add_seg_token, build_model, configure_trainable_parameters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
#  Distributed helpers
# ──────────────────────────────────────────────────────────────


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank
    return 0, 1, 0


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def get_world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def reduce_value(value: float, device: torch.device) -> float:
    if not dist.is_initialized():
        return value
    t = torch.tensor(value, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return t.item()


# ──────────────────────────────────────────────────────────────
#  Utility
# ──────────────────────────────────────────────────────────────


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Interpolation backward may lack a deterministic CUDA implementation.
    # Request deterministic kernels where supported, and record warnings otherwise.
    torch.use_deterministic_algorithms(True, warn_only=True)


_DTYPE_MAP = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def get_dtype(cfg: dict) -> torch.dtype:
    return _DTYPE_MAP.get(cfg.get("dtype", "bfloat16"), torch.bfloat16)


def dataset_kwargs_from_cfg(cfg: dict) -> dict:
    d = cfg.get("data", {})
    return {
        "rule_metric_mode": d.get("rule_metric_mode", "distance"),
        "rule_gaussian_sigma": float(d.get("rule_gaussian_sigma", 12.0)),
        "rule_backend": d.get("rule_backend", "opencv"),
    }


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def checkpoint_model_state(model: nn.Module, trainable_only: bool) -> dict:
    """Return the full state or trainable parameters and persistent buffers."""
    raw = unwrap_model(model)
    state = raw.state_dict()
    if not trainable_only:
        return state
    return compact_state(raw)


# ──────────────────────────────────────────────────────────────
#  Validation
# ──────────────────────────────────────────────────────────────


@torch.no_grad()
def validate(model, loader, device, dtype):
    model.eval()
    total_loss = 0.0
    total_intersection = 0.0
    total_union = 0.0
    acc_iou_sum = 0.0
    count = 0
    n_samples = 0

    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            output = model(**batch)
        if output.loss is not None:
            total_loss += output.loss.item()
            count += 1

        if output.mask_logits is not None and "gt_masks" in batch:
            B = output.mask_logits.shape[0]
            n_samples += B
            pred = (output.mask_logits > 0).float()
            gt = batch["gt_masks"].float()
            inter = (pred * gt).sum(dim=(1, 2, 3))
            union = pred.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3)) - inter
            iou = inter / (union + 1e-6)
            iou[union == 0] = 1.0
            acc_iou_sum += iou.sum().item()
            total_intersection += inter.sum().item()
            total_union += union.sum().item()

    if dist.is_initialized():
        stats = torch.tensor(
            [
                total_loss,
                float(count),
                acc_iou_sum,
                total_intersection,
                total_union,
                float(n_samples),
            ],
            device=device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss = stats[0].item()
        count = int(stats[1].item())
        acc_iou_sum = stats[2].item()
        total_intersection = stats[3].item()
        total_union = stats[4].item()
        n_samples = int(stats[5].item())

    avg_loss = total_loss / max(count, 1)
    giou = acc_iou_sum / max(n_samples, 1)
    ciou = total_intersection / (total_union + 1e-6)

    model.train()
    return avg_loss, giou, ciou


# ──────────────────────────────────────────────────────────────
#  Training loop
# ──────────────────────────────────────────────────────────────


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    epoch,
    cfg,
    device,
    dtype,
    *,
    scaler=None,
    writer=None,
    global_step=0,
):
    model.train()
    accum = cfg.get("gradient_accumulation_steps", 1)
    max_norm = cfg.get("max_grad_norm", 1.0)
    log_every = cfg.get("logging_steps", 50)
    use_scaler = scaler is not None

    totals = {
        "loss": 0.0,
        "bce": 0.0,
        "dice": 0.0,
        "ce": 0.0,
    }
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        with torch.amp.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            output = model(**batch)
            loss = output.loss / accum
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {step}")

        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        should_step = ((step + 1) % accum == 0) or ((step + 1) == len(loader))
        if should_step:
            if use_scaler:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm
                )
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

        totals["loss"] += output.loss.item()
        for key, attr in [("bce", "mask_bce_loss"), ("dice", "mask_dice_loss"), ("ce", "ce_loss")]:
            v = getattr(output, attr, None)
            if v is not None:
                totals[key] += v.item()

        if (step + 1) % log_every == 0 and is_main_process():
            n = step + 1
            lr = scheduler.get_last_lr()[0]
            parts = [f"loss={totals['loss'] / n:.4f}"]
            if totals["ce"]:
                parts.append(f"ce={totals['ce'] / n:.4f}")
            if totals["bce"]:
                parts.append(f"bce={totals['bce'] / n:.4f}")
            if totals["dice"]:
                parts.append(f"dice={totals['dice'] / n:.4f}")
            log.info(f"  E{epoch} S{n}/{len(loader)} | {' '.join(parts)} lr={lr:.2e}")

            if writer is not None:
                writer.add_scalar("train/loss", totals["loss"] / n, global_step)
                writer.add_scalar("train/lr", lr, global_step)
                if totals["ce"]:
                    writer.add_scalar("train/ce_loss", totals["ce"] / n, global_step)
                if totals["bce"]:
                    writer.add_scalar("train/bce_loss", totals["bce"] / n, global_step)
                if totals["dice"]:
                    writer.add_scalar("train/dice_loss", totals["dice"] / n, global_step)

    return totals["loss"] / max(len(loader), 1), global_step


# ──────────────────────────────────────────────────────────────
#  Training
# ──────────────────────────────────────────────────────────────


def train(
    model,
    training_cfg,
    train_ds,
    val_ds,
    collate,
    cfg,
    device,
    local_rank,
    output_dir,
    resume=None,
    resume_weights_only=False,
):
    dtype = get_dtype(cfg)
    nw = cfg["data"].get("num_workers", 4)
    batch_size = training_cfg["batch_size"]
    epochs = training_cfg["epochs"]
    accum = training_cfg.get("gradient_accumulation_steps", 1)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)

    if cfg.get("gradient_checkpointing", False):
        raw = unwrap_model(model)
        if hasattr(raw.qwen, "gradient_checkpointing_enable"):
            raw.qwen.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if is_main_process():
                log.info("Gradient checkpointing enabled for Qwen")

    start_epoch = 1
    best_metric = -float("inf")
    global_step = 0
    ckpt_state = None
    resume_rng = None
    resume_no_improve = 0

    if resume and os.path.exists(resume):
        if is_main_process():
            log.info(
                f"Loading weights from {resume}{' (weights only)' if resume_weights_only else ''}"
            )
        ckpt_state = torch.load(resume, map_location=device, weights_only=False)
        checked_load(model, ckpt_state["model_state_dict"])
        if not resume_weights_only:
            start_epoch = ckpt_state.get("epoch", 0) + 1
            best_metric = ckpt_state.get("best_metric", -ckpt_state.get("best_loss", float("inf")))
            global_step = ckpt_state.get("global_step", 0)
            resume_rng = ckpt_state.get("rng_state")
            resume_no_improve = ckpt_state.get("no_improve_count", 0)
            if resume_rng is None:
                raise RuntimeError("Exact resume requires saved RNG state")

    ddp_model = model
    if dist.is_initialized():
        ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        if is_main_process():
            log.info(f"DDP enabled: {get_world_size()} GPUs")

    train_sampler = DistributedSampler(train_ds, shuffle=True) if dist.is_initialized() else None
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=nw,
        collate_fn=collate,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = None
    if val_ds is not None and len(val_ds) > 0:
        val_sampler = DistributedSampler(val_ds, shuffle=False) if dist.is_initialized() else None
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=nw,
            collate_fn=collate,
            pin_memory=True,
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    betas = tuple(training_cfg.get("betas", [0.9, 0.95]))
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg.get("weight_decay", 0.0),
        betas=betas,
    )

    steps_per_epoch = math.ceil(len(train_loader) / accum)
    total_steps = epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=training_cfg.get("warmup_steps", 100),
        num_training_steps=total_steps,
    )

    if ckpt_state is not None:
        if not resume_weights_only:
            if "optimizer_state_dict" in ckpt_state:
                try:
                    optimizer.load_state_dict(ckpt_state["optimizer_state_dict"])
                    if is_main_process():
                        log.info("Restored optimizer state")
                except (ValueError, RuntimeError) as e:
                    raise RuntimeError("Optimizer restore failed") from e
            if "scheduler_state_dict" in ckpt_state:
                try:
                    scheduler.load_state_dict(ckpt_state["scheduler_state_dict"])
                    if is_main_process():
                        log.info("Restored scheduler state")
                except Exception:
                    raise RuntimeError("Scheduler restore failed")
        del ckpt_state

    scaler = None
    if dtype == torch.float16:
        scaler = torch.amp.GradScaler("cuda")
        if is_main_process():
            log.info("Using GradScaler for fp16 training")

    writer = None
    if cfg.get("report_to", "none") == "tensorboard" and is_main_process():
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = output_dir / "runs"
            writer = SummaryWriter(str(tb_dir))
            log.info(f"TensorBoard: {tb_dir}")
        except ImportError:
            log.warning("tensorboard not installed, pip install tensorboard")

    patience = training_cfg.get("early_stopping_patience", 0)
    no_improve_count = resume_no_improve
    eval_every = training_cfg.get("eval_steps", 0)
    save_limit = training_cfg.get("save_total_limit", 0)
    trainable_only_ckpt = cfg.get("checkpoint", {}).get("trainable_only", False)
    save_epoch_checkpoints = cfg.get("checkpoint", {}).get("save_epoch_checkpoints", True)
    selection_metric_name = cfg.get("checkpoint", {}).get("selection_metric", "ciou").lower()
    if selection_metric_name != "ciou":
        raise ValueError("RAViL checkpoint selection uses validation cumulative IoU")

    if is_main_process():
        log.info(
            f"Steps/epoch={steps_per_epoch}  Total steps={total_steps}  "
            f"Effective batch={batch_size * accum * get_world_size()}"
        )
    if resume_rng is not None:
        restore_rng(resume_rng)

    for epoch in range(start_epoch, epochs + 1):
        epoch_started = time.monotonic()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if is_main_process():
            log.info(f"Epoch {epoch}/{epochs}")

        avg_loss, global_step = train_one_epoch(
            ddp_model,
            train_loader,
            optimizer,
            scheduler,
            epoch,
            training_cfg,
            device,
            dtype,
            scaler=scaler,
            writer=writer,
            global_step=global_step,
        )
        avg_loss = reduce_value(avg_loss, device)

        val_loss, val_giou, val_ciou = None, None, None
        do_eval = val_loader is not None and (eval_every == 0 or epoch % eval_every == 0)
        if do_eval:
            val_loss, val_giou, val_ciou = validate(ddp_model, val_loader, device, dtype)
            if is_main_process():
                log.info(
                    f"Epoch {epoch}  train_loss={avg_loss:.4f}  "
                    f"val_loss={val_loss:.4f}  "
                    f"val_gIoU={val_giou:.4f}  val_cIoU={val_ciou:.4f}"
                )
                if writer:
                    writer.add_scalar("val/loss", val_loss, global_step)
                    writer.add_scalar("val/gIoU", val_giou, global_step)
                    writer.add_scalar("val/cIoU", val_ciou, global_step)
        elif is_main_process():
            log.info(f"Epoch {epoch}  avg_loss={avg_loss:.4f}")

        should_stop = False
        if is_main_process():
            model_state = checkpoint_model_state(ddp_model, trainable_only_ckpt)
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model_state,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "global_step": global_step,
                "train_loss": avg_loss,
                "val_loss": val_loss,
                "val_giou": val_giou,
                "val_ciou": val_ciou,
                "best_metric": best_metric,
                "selection_metric": selection_metric_name,
                "config": cfg,
                "rng_state": rng_state(),
                "no_improve_count": no_improve_count,
                "format_version": 2,
                "checkpoint_format": ("trainable_and_buffers" if trainable_only_ckpt else "full"),
            }
            if save_epoch_checkpoints:
                save_path = output_dir / f"epoch_{epoch}.pt"
                torch.save(ckpt, save_path)

                if save_limit > 0:
                    old = sorted(output_dir.glob("epoch_*.pt"), key=lambda p: p.stat().st_mtime)
                    while len(old) > save_limit:
                        old.pop(0).unlink()

            selected_validation_metric = val_ciou
            metric = (
                selected_validation_metric if selected_validation_metric is not None else -avg_loss
            )
            if metric > best_metric:
                best_metric = metric
                ckpt["best_metric"] = best_metric
                ckpt["no_improve_count"] = 0
                atomic_checkpoint(ckpt, output_dir / "best.pt", unwrap_model(ddp_model))
                log.info(f"  New best {selection_metric_name}: {metric:.4f}")
                log.info("Checkpoint saved")
                no_improve_count = 0
            else:
                no_improve_count += 1

            if patience > 0 and no_improve_count >= patience:
                log.info(f"Early stopping at epoch {epoch} (patience={patience})")
                should_stop = True
            log.info("EPOCH_TIMING epoch=%d seconds=%.2f", epoch, time.monotonic() - epoch_started)

        if patience > 0 and dist.is_initialized():
            flag = torch.tensor([int(should_stop)], device=device)
            dist.broadcast(flag, src=0)
            should_stop = flag.item() == 1

        if dist.is_initialized():
            dist.barrier()

        if should_stop:
            break

    if writer:
        writer.close()

    return unwrap_model(ddp_model)


# ──────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--seed", type=int, default=None, help="Override the config seed for repeated runs."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output_dir without duplicating the config.",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--resume_weights_only",
        action="store_true",
        help="Load model weights from --resume but start a fresh optimizer, scheduler, and epoch counter.",
    )
    args = parser.parse_args()

    rank, world_size, local_rank = setup_distributed()

    if not is_main_process():
        logging.getLogger().setLevel(logging.WARNING)

    cfg = load_config(args.config, args.seed)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    set_seed(cfg.get("seed", 42))
    method = "ravil"
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if is_main_process():
        log.info(f"Method: {method}  Device: {device}  World size: {world_size}")

    if is_main_process():
        log.info("Loading processor...")
    processor = AutoProcessor.from_pretrained(cfg["model"]["qwen_model_name"])

    if is_main_process():
        log.info("Building model...")
    model = build_model(cfg)

    model = add_seg_token(model, processor)

    from data.dataset import RuleCDDataset, collate_fn

    if is_main_process():
        log.info("Loading datasets...")
    _dk = dataset_kwargs_from_cfg(cfg)
    train_ds = RuleCDDataset(
        cfg["data"]["jsonl_path"],
        split="train",
        sam_image_size=cfg["data"].get("sam_image_size", 1024),
        mask_size=cfg["data"].get("mask_size", 512),
        max_samples=cfg["data"].get("max_samples"),
        use_rule_mask=cfg["data"].get("use_rule_mask", True),
        **_dk,
    )

    val_ds = None
    if cfg.get("eval_during_training", True):
        val_split = cfg["data"].get("val_split", "val")
        val_ds = RuleCDDataset(
            cfg["data"]["jsonl_path"],
            split=val_split,
            sam_image_size=cfg["data"].get("sam_image_size", 1024),
            mask_size=cfg["data"].get("mask_size", 512),
            use_rule_mask=cfg["data"].get("use_rule_mask", True),
            **_dk,
        )
        if len(val_ds) == 0:
            if is_main_process():
                log.warning(f"No '{val_split}' samples found, validation disabled")
            val_ds = None

    if is_main_process():
        log.info(f"  Train: {len(train_ds)} samples")
        if val_ds:
            log.info(f"  Val:   {len(val_ds)} samples")

    mask_labels = cfg.get("data", {}).get("mask_labels", False)
    collate = partial(collate_fn, processor=processor, mask_labels=mask_labels)
    if is_main_process() and mask_labels:
        log.info("Labels masking enabled: CE loss only on assistant tokens")

    training_cfg = cfg["training"]
    model = configure_trainable_parameters(model, cfg.get("lora", {}), cfg.get("model", {}))
    model = train(
        model,
        training_cfg,
        train_ds,
        val_ds,
        collate,
        cfg,
        device,
        local_rank,
        output_dir=Path(cfg["output_dir"]),
        resume=args.resume,
        resume_weights_only=args.resume_weights_only,
    )

    if is_main_process():
        log.info("Training complete.")

    cleanup_distributed()


if __name__ == "__main__":
    main()
