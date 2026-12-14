"""Construction and trainable components of the RAViL main model."""

import logging

import torch.distributed as dist

log = logging.getLogger(__name__)


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def build_model(cfg: dict):
    from model.ravil import RAViLModel

    model_cfg = dict(cfg["model"])
    model_cfg.pop("train_token_embeddings", None)
    return RAViLModel(**model_cfg, **cfg.get("loss", {}))


def setup_lora(model, lora_cfg: dict):
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError("Install peft to train RAViL with LoRA") from exc

    config = LoraConfig(
        r=lora_cfg.get("r", 8),
        lora_alpha=lora_cfg.get("alpha", 16),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.qwen = get_peft_model(model.qwen, config)
    trainable = sum(p.numel() for p in model.qwen.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.qwen.parameters())
    if is_main_process():
        log.info(f"LoRA: {trainable:,} / {total:,} trainable ({100 * trainable / total:.2f}%)")
    return model


def add_seg_token(model, processor):
    tokenizer = processor.tokenizer
    num_added = tokenizer.add_tokens(["[SEG]"])
    if num_added > 0:
        model.qwen.resize_token_embeddings(len(tokenizer))
        model.seg_token_idx = tokenizer.convert_tokens_to_ids("[SEG]")
        for p in model.qwen.get_input_embeddings().parameters():
            p.requires_grad = True
        if hasattr(model.qwen, "lm_head"):
            for p in model.qwen.lm_head.parameters():
                p.requires_grad = True
    model.seg_token_idx = tokenizer.convert_tokens_to_ids("[SEG]")
    return model


def configure_trainable_parameters(model, lora_cfg, model_cfg=None):
    model_cfg = model_cfg or {}
    for p in model.qwen.parameters():
        p.requires_grad = False
    if lora_cfg.get("enabled", True):
        model = setup_lora(model, lora_cfg)
    if model_cfg.get("train_token_embeddings", True):
        for name, p in model.qwen.named_parameters():
            if "embed_tokens" in name or "lm_head" in name:
                p.requires_grad = True
    for module in (
        model.segmentation_projection,
        model.merged_token_projection,
        model.full_resolution_projection,
        model.dense_feature_projection,
        model.temporal_fusion,
        model.rule_field_modulation,
        model.coarse_prompt_proj,
        model.sam2_mask_decoder,
    ):
        for p in module.parameters():
            p.requires_grad = True
    model.rule_logit_prior_strength.requires_grad = True
    model.sam2_coarse_logit_alpha.requires_grad = True
    return model
