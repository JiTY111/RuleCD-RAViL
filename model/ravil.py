"""RAViL: rule-aware vision-language model for rule-guided SCD.

Dual-path summary:
  - Merged path: LLM hidden_states[-2] at image positions  (d_qwen)
  - Full path:   ViT last_hidden_state (raw patches)        (d_vis)
  - Semantic residual: LLM_features - pool(ViT_features)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3VLForConditionalGeneration

from .initialization import advance_projection_rng
from .losses import dice_loss, focal_bce_loss
from .rule_field_encoder import RuleFieldModulation


@dataclass
class RAViLOutput:
    loss: Optional[torch.Tensor] = None
    ce_loss: Optional[torch.Tensor] = None
    mask_bce_loss: Optional[torch.Tensor] = None
    mask_dice_loss: Optional[torch.Tensor] = None
    mask_logits: Optional[torch.Tensor] = None


def _split_sizes_full_and_merged(
    image_grid_thw: torch.Tensor, spatial_merge_size: int
) -> tuple[list[int], list[int]]:
    g = image_grid_thw.long()
    full_sizes = (g[:, 0] * g[:, 1] * g[:, 2]).tolist()
    mu = spatial_merge_size**2
    merged_sizes = [f // mu for f in full_sizes]
    return (full_sizes, merged_sizes)


class RAViLModel(nn.Module):
    """Rule-Aware Vision-Language baseline for rule-guided semantic change detection."""

    def __init__(
        self,
        qwen_model_name: str,
        freeze_vlm: bool = True,
        seg_token_idx: int = -1,
        lambda_ce: float = 1.0,
        lambda_bce: float = 2.0,
        lambda_dice: float = 0.5,
        rule_hidden_dim: int = 64,
        downsample_ratio: float = 0.5,
        use_custom_attn_mask: bool = True,
        rule_logit_prior_strength_init: float = 0.1,
        sam2_path: Optional[str] = None,
        sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        sam2_ckpt: Optional[str] = None,
        sam2_use_coarse_dense_prompt: bool = True,
        sam2_coarse_logit_alpha_init: float = 0.0,
    ):
        super().__init__()
        self.qwen = Qwen3VLForConditionalGeneration.from_pretrained(
            qwen_model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.d_qwen = self.qwen.config.text_config.hidden_size
        vcfg = self.qwen.config.vision_config
        self.d_vis = vcfg.hidden_size
        self.d_llm_vis = vcfg.out_hidden_size
        self.spatial_merge_size = int(vcfg.spatial_merge_size)
        self.downsample_ratio = downsample_ratio
        self.use_custom_attn_mask = use_custom_attn_mask
        self.rule_logit_prior_strength = nn.Parameter(
            torch.tensor(float(rule_logit_prior_strength_init), dtype=torch.float32)
        )
        self.sam2_use_coarse_dense_prompt = bool(sam2_use_coarse_dense_prompt)
        if freeze_vlm:
            for p in self.qwen.parameters():
                p.requires_grad = False
        D = 256
        self.d_seg = D
        self.seg_token_idx = seg_token_idx
        scale_factor = int(1 / downsample_ratio)
        expanded_dim = D * scale_factor**2
        self.post_unshuffle_dim = expanded_dim * scale_factor**2
        self.segmentation_projection = nn.Sequential(
            nn.Linear(self.d_qwen, D), nn.GELU(), nn.Linear(D, D)
        )
        self.merged_token_projection = nn.Sequential(
            nn.Linear(self.d_qwen, D), nn.GELU(), nn.Linear(D, expanded_dim)
        )
        self.full_resolution_projection = nn.Sequential(
            nn.Linear(self.d_vis, D), nn.GELU(), nn.Linear(D, expanded_dim)
        )
        self.dense_feature_projection = nn.Sequential(
            nn.Linear(self.post_unshuffle_dim, D), nn.GELU(), nn.Linear(D, D)
        )
        self.temporal_fusion = nn.Sequential(nn.Linear(D * 2, D), nn.GELU(), nn.Linear(D, D))
        advance_projection_rng(D)
        if sam2_path is None:
            raise ValueError("sam2_path is required for the mask decoder")
        self._init_sam2(sam2_path, sam2_config, sam2_ckpt)
        self.coarse_prompt_proj = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1), nn.GELU(), nn.Conv2d(64, D, kernel_size=1)
        )
        self.sam2_coarse_logit_alpha = nn.Parameter(
            torch.tensor(float(sam2_coarse_logit_alpha_init), dtype=torch.float32)
        )
        self.rule_field_modulation = RuleFieldModulation(
            context_dim=D, rule_ch=2, hidden_dim=rule_hidden_dim, out_channels=D
        )
        self.lambda_ce = lambda_ce
        self.lambda_bce = lambda_bce
        self.lambda_dice = lambda_dice

    def _init_sam2(self, sam2_path: str, config_name: str, ckpt: Optional[str]):
        if sam2_path not in sys.path:
            sys.path.insert(0, sam2_path)
        from sam2.build_sam import build_sam2

        sam2 = build_sam2(config_name, ckpt, device="cpu")
        self.sam2_image_encoder = sam2.image_encoder
        self.sam2_mask_decoder = sam2.sam_mask_decoder
        self.sam2_prompt_encoder = sam2.sam_prompt_encoder
        self.use_high_res_features = getattr(sam2, "use_high_res_features_in_sam", False)
        for p in self.sam2_image_encoder.parameters():
            p.requires_grad = False
        for p in self.sam2_prompt_encoder.parameters():
            p.requires_grad = False
        for p in self.sam2_mask_decoder.parameters():
            p.requires_grad = True

    def pixel_unshuffle(self, x: torch.Tensor, scale_factor: float = 2.0) -> torch.Tensor:
        B, C, H, W = x.shape
        s = int(scale_factor)
        assert H % s == 0 and W % s == 0
        x = x.view(B, C, H // s, s, W // s, s)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(B, C * s * s, H // s, W // s)
        return x

    def _get_vlm_model(self):
        qwen = self.qwen
        if hasattr(qwen, "peft_config"):
            qwen = qwen.base_model.model
        return qwen.model

    def _build_seg_attn_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mm_token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L = input_ids.shape
        device = input_ids.device
        dtype = torch.bfloat16
        causal = torch.triu(
            torch.full((L, L), float("-inf"), device=device, dtype=dtype), diagonal=1
        )
        mask_4d = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1).clone()
        if attention_mask is not None and attention_mask.dim() == 2:
            pad_key = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            mask_4d = mask_4d.masked_fill(pad_key, float("-inf"))
        if mm_token_type_ids is not None:
            is_img = mm_token_type_ids > 0
        else:
            is_img = torch.zeros(B, L, dtype=torch.bool, device=device)
        is_seg = input_ids == self.seg_token_idx
        has_seg = is_seg.any(dim=1)
        img_q = is_img & has_seg.unsqueeze(1)
        img_to_img = img_q.unsqueeze(2) & is_img.unsqueeze(1)
        mask_4d[:, 0].masked_fill_(img_to_img, 0.0)
        img_to_seg = img_q.unsqueeze(2) & is_seg.unsqueeze(1)
        mask_4d[:, 0].masked_fill_(img_to_seg, 0.0)
        if attention_mask is not None and attention_mask.dim() == 2:
            mask_4d = mask_4d.masked_fill(pad_key, float("-inf"))
        diag = torch.eye(L, device=device, dtype=torch.bool)
        mask_4d[:, 0, diag] = 0.0
        return mask_4d

    def _extract_seg_hidden(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        seg_mask = input_ids == self.seg_token_idx
        B, L_input = seg_mask.shape
        L_hidden = hidden_states.shape[1]
        if L_hidden > L_input:
            pad = torch.zeros(B, L_hidden - L_input, device=seg_mask.device, dtype=torch.bool)
            seg_mask = torch.cat([pad, seg_mask], dim=1)
        elif L_hidden < L_input:
            seg_mask = seg_mask[:, -L_hidden:]
        seg_hidden = hidden_states[seg_mask]
        if seg_hidden.shape[0] == 0:
            return hidden_states[:, -1, :]
        if seg_hidden.shape[0] == B:
            return seg_hidden
        return seg_hidden.view(B, -1, hidden_states.shape[-1]).mean(dim=1)

    def _reconstruct_dual_path_features(
        self,
        hidden_states: torch.Tensor,
        vision_out,
        mm_token_type_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        batch_idx: int,
        img_order: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, int, int]:
        """Dual-path with LLM features (merged) + ViT features (full).

        Args:
            hidden_states: LLM hidden_states[-2], [B, L, d_qwen].
            vision_out: ViT output (only last_hidden_state used for full-res).
            mm_token_type_ids: [B, L], marks image token positions.
            img_order: 0 for T1, 1 for T2.
        """
        full_sizes, merged_sizes = _split_sizes_full_and_merged(
            image_grid_thw, self.spatial_merge_size
        )
        img_idx = 2 * batch_idx + img_order
        f_start = sum(full_sizes[:img_idx])
        f_end = f_start + full_sizes[img_idx]
        vf = vision_out.last_hidden_state[f_start:f_end].float()
        is_img = mm_token_type_ids[batch_idx] > 0
        img_positions = is_img.nonzero(as_tuple=False).flatten()
        local_start = sum(merged_sizes[2 * batch_idx : img_idx])
        local_end = local_start + merged_sizes[img_idx]
        positions = img_positions[local_start:local_end]
        vm = hidden_states[batch_idx, positions].float()
        t, h, w = image_grid_thw[img_idx].tolist()
        assert t == 1
        Hm, Wm = (h // self.spatial_merge_size, w // self.spatial_merge_size)
        assert Hm * Wm == vm.shape[0], (
            f"Expected {Hm * Wm} merged tokens, got {vm.shape[0]} (img_idx={img_idx}, grid={h}x{w}, merge={self.spatial_merge_size})"
        )
        scale = int(1 / self.downsample_ratio)
        vm_proj = self.merged_token_projection(vm)
        vm_grid = vm_proj.view(Hm, Wm, -1).permute(2, 0, 1)
        vf_proj = self.full_resolution_projection(vf)
        vf_grid = vf_proj.view(h, w, -1).permute(2, 0, 1)
        vf_grid_pooled = F.avg_pool2d(
            vf_grid.unsqueeze(0),
            kernel_size=self.spatial_merge_size,
            stride=self.spatial_merge_size,
        ).squeeze(0)
        residual = vm_grid - vf_grid_pooled
        residual_unshuffled = self.pixel_unshuffle(residual.unsqueeze(0), scale).squeeze(0)
        vf_unshuffled = self.pixel_unshuffle(vf_grid.unsqueeze(0), scale).squeeze(0)
        H_high, W_high = vf_unshuffled.shape[-2:]
        residual_upsampled = F.interpolate(
            residual_unshuffled.unsqueeze(0),
            size=(H_high, W_high),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        f_grid_high = vf_unshuffled + residual_upsampled
        return (f_grid_high.to(dtype), H_high, W_high)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        rule_fields: Optional[torch.Tensor] = None,
        gt_masks: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> RAViLOutput:
        device = input_ids.device
        B = input_ids.shape[0]
        D = self.d_seg
        t2_images = kwargs.get("t2_images")
        position_ids = None
        effective_attn_mask = attention_mask
        mm_token_type_ids = kwargs.get("mm_token_type_ids")
        if (
            self.use_custom_attn_mask
            and mm_token_type_ids is not None
            and (image_grid_thw is not None)
        ):
            vlm = self._get_vlm_model()
            if hasattr(vlm, "compute_3d_position_ids"):
                with torch.no_grad():
                    position_ids = vlm.compute_3d_position_ids(
                        input_ids=input_ids,
                        inputs_embeds=None,
                        image_grid_thw=image_grid_thw,
                        attention_mask=attention_mask,
                        mm_token_type_ids=mm_token_type_ids,
                    )
                effective_attn_mask = self._build_seg_attn_mask(
                    input_ids, attention_mask, mm_token_type_ids
                )
        qwen_kwargs = dict(
            input_ids=input_ids,
            attention_mask=effective_attn_mask,
            position_ids=position_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )
        if mm_token_type_ids is not None:
            qwen_kwargs["mm_token_type_ids"] = mm_token_type_ids
        qwen_out = self.qwen(**qwen_kwargs)
        hidden = qwen_out.hidden_states[-2]
        ce_loss = qwen_out.loss
        seg_hidden = self._extract_seg_hidden(hidden, input_ids)
        seg_embed = self.segmentation_projection(seg_hidden.float())
        mask_logits = None
        mask_bce_loss = None
        mask_dice_loss = None
        if pixel_values is not None and image_grid_thw is not None:
            assert mm_token_type_ids is not None, (
                "mm_token_type_ids required for LLM pixel feature extraction"
            )
            vlm = self._get_vlm_model()
            _vis = vlm.visual
            vis_dtype = _vis.dtype
            vision_out = _vis(pixel_values.to(vis_dtype), grid_thw=image_grid_thw, return_dict=True)
            outs_high = []
            H_ref, W_ref = (0, 0)
            for b in range(B):
                f_high_t1, _, _ = self._reconstruct_dual_path_features(
                    hidden,
                    vision_out,
                    mm_token_type_ids,
                    image_grid_thw,
                    b,
                    img_order=0,
                    dtype=torch.float32,
                )
                f_high_t2, Hh, Wh = self._reconstruct_dual_path_features(
                    hidden,
                    vision_out,
                    mm_token_type_ids,
                    image_grid_thw,
                    b,
                    img_order=1,
                    dtype=torch.float32,
                )
                H_ref, W_ref = (Hh, Wh)
                if f_high_t1.shape[-2:] != f_high_t2.shape[-2:]:
                    f_high_t1 = F.interpolate(
                        f_high_t1.unsqueeze(0), size=(Hh, Wh), mode="bilinear", align_corners=False
                    ).squeeze(0)
                outs_high.append(torch.stack([f_high_t1, f_high_t2], dim=0))
            t1t2_high = torch.stack(outs_high, dim=0)
            f_stack_high_t2 = t1t2_high[:, 1]
            f_stack_high_t1 = t1t2_high[:, 0]
            f_high_t2_flat = f_stack_high_t2.flatten(2).permute(0, 2, 1)
            f_high_t1_flat = f_stack_high_t1.flatten(2).permute(0, 2, 1)
            f_high_t2_proj = self.dense_feature_projection(f_high_t2_flat)
            f_high_t1_proj = self.dense_feature_projection(f_high_t1_flat)
            f_change_high = torch.cat([f_high_t2_proj, f_high_t2_proj - f_high_t1_proj], dim=-1)
            f_fused_high = self.temporal_fusion(f_change_high)
            f_high_2d = f_fused_high.permute(0, 2, 1).view(B, D, H_ref, W_ref)
            rule_prior_gate = None
            if rule_fields is not None:
                rf_sam = F.interpolate(
                    rule_fields.float(), (H_ref, W_ref), mode="bilinear", align_corners=False
                )
                gate = self.rule_field_modulation(rf_sam, seg_embed)
                gate = gate.to(dtype=f_high_2d.dtype)
                rule_prior_gate = gate
                f_high_2d = f_high_2d * gate
            f_gated_flat = f_high_2d.flatten(2).permute(0, 2, 1)
            mask_logits = torch.matmul(f_gated_flat, seg_embed.unsqueeze(-1))
            mask_logits = mask_logits.view(B, H_ref, W_ref, 1).permute(0, 3, 1, 2)
            mask_logits = mask_logits / math.sqrt(D)
            if rule_prior_gate is not None:
                rule_prior = rule_prior_gate.mean(dim=1, keepdim=True)
                rule_prior = rule_prior - rule_prior.mean(dim=(2, 3), keepdim=True)
                rule_prior = rule_prior / rule_prior.std(dim=(2, 3), keepdim=True).clamp_min(1e-06)
                strength = self.rule_logit_prior_strength.to(dtype=mask_logits.dtype)
                mask_logits = mask_logits + strength * rule_prior.to(dtype=mask_logits.dtype)
            else:
                raise ValueError("rule_fields is required for RAViL")
            coarse_mask_logits = mask_logits
            if t2_images is None:
                raise ValueError("t2_images is required for the mask decoder")
            with torch.no_grad():
                sam_out = self.sam2_image_encoder(t2_images)
                image_embeddings = sam_out["vision_features"]
                backbone_fpn = sam_out["backbone_fpn"]
            high_res_features = None
            if self.use_high_res_features and len(backbone_fpn) >= 3:
                high_res_features = [
                    self.sam2_mask_decoder.conv_s0(backbone_fpn[0]),
                    self.sam2_mask_decoder.conv_s1(backbone_fpn[1]),
                ]
            dense_pe = self.sam2_prompt_encoder.get_dense_pe()
            prompt_embeds = seg_embed.view(B, -1, D).to(dtype=image_embeddings.dtype)
            no_mask = self.sam2_prompt_encoder.no_mask_embed.weight
            no_mask = no_mask.unsqueeze(0).expand(B, -1, -1, -1)
            H_feat, W_feat = image_embeddings.shape[-2:]
            dense_prompt = no_mask.reshape(B, -1, 1, 1).expand(-1, -1, H_feat, W_feat)
            if self.sam2_use_coarse_dense_prompt:
                coarse_dense = F.interpolate(
                    coarse_mask_logits.float(),
                    size=(H_feat, W_feat),
                    mode="bilinear",
                    align_corners=False,
                )
                dense_prompt = dense_prompt + self.coarse_prompt_proj(coarse_dense).to(
                    dtype=dense_prompt.dtype
                )
            sam_mask_logits, _iou, _tokens, _obj_scores = self.sam2_mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=dense_pe,
                sparse_prompt_embeddings=prompt_embeds,
                dense_prompt_embeddings=dense_prompt,
                multimask_output=False,
                repeat_image=False,
                high_res_features=high_res_features,
            )
            mask_logits = sam_mask_logits[:, :1]
            coarse_at_sam = F.interpolate(
                coarse_mask_logits,
                size=mask_logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            mask_logits = mask_logits + self.sam2_coarse_logit_alpha.to(
                dtype=mask_logits.dtype
            ) * coarse_at_sam.to(dtype=mask_logits.dtype)
            target_size = gt_masks.shape[-2:] if gt_masks is not None else (512, 512)
            mask_logits = F.interpolate(
                mask_logits, size=target_size, mode="bilinear", align_corners=False
            ).to(hidden.dtype)
        mask_bce_loss = None
        mask_dice_loss = None
        if gt_masks is not None and mask_logits is not None:
            mask_bce_loss = focal_bce_loss(mask_logits.float(), gt_masks.float())
            mask_dice_loss = dice_loss(mask_logits.float(), gt_masks.float()).mean()
        total = torch.tensor(0.0, device=device)
        if ce_loss is not None:
            total = total + self.lambda_ce * ce_loss
        if mask_bce_loss is not None:
            total = total + self.lambda_bce * mask_bce_loss
        if mask_dice_loss is not None:
            total = total + self.lambda_dice * mask_dice_loss
        return RAViLOutput(
            loss=total,
            ce_loss=ce_loss,
            mask_bce_loss=mask_bce_loss,
            mask_dice_loss=mask_dice_loss,
            mask_logits=mask_logits,
        )
