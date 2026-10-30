from typing import Any, Dict, Optional, Tuple, Union
from diffusers import DiffusionPipeline
from diffusers.models import FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, is_torch_version, logging, scale_lora_layers, unscale_lora_layers
import torch
import numpy as np
import inspect


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name



DEFAULT_FLUX_TEACACHE_COEFFICIENTS = [
    4.98651651e+02,
    -2.83781631e+02,
    5.58554382e+01,
    -3.82021401e+00,
    2.64230861e-01,
]


def _clean_text_for_csv(value: Any) -> str:
    """Make long prompts safe for one-record-per-line CSV output."""
    if value is None:
        return ""
    return " ".join(str(value).replace("\r\n", "\n").replace("\r", "\n").splitlines()).strip()


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if not np.isfinite(out):
        return default
    return out


def _safe_mean_abs(tensor: Optional[torch.Tensor]) -> float:
    if tensor is None:
        return 0.0
    return _to_float(tensor.detach().abs().mean().float().cpu().item())


def _safe_relative_l1(current: torch.Tensor, previous: torch.Tensor) -> tuple[float, float, float]:
    """Return (numerator_l1, denominator_l1, numerator/denominator)."""
    numerator = _safe_mean_abs(current - previous)
    denominator = _safe_mean_abs(previous)
    if denominator <= 0:
        return numerator, denominator, 0.0
    return numerator, denominator, numerator / denominator


def _parse_coefficients(coefficients: Optional[Any]) -> list[float]:
    if coefficients is None:
        return list(DEFAULT_FLUX_TEACACHE_COEFFICIENTS)
    if isinstance(coefficients, str):
        parts = [p.strip() for p in coefficients.split(",") if p.strip()]
        if not parts:
            return list(DEFAULT_FLUX_TEACACHE_COEFFICIENTS)
        return [float(p) for p in parts]
    return [float(x) for x in coefficients]


def _poly_pred(input_diff: float, coefficients: list[float]) -> float:
    try:
        pred = float(np.poly1d(coefficients)(input_diff))
    except Exception:
        pred = 0.0
    if not np.isfinite(pred):
        pred = 0.0
    return pred


def _normalize_q_hat_dict(raw: Any, default_level: float = 0.95) -> dict[str, list[float]]:
    """Accept either a master dict {"0.95": [...]} or a single-level JSON with {"all_list": [...]}."""
    if not isinstance(raw, dict):
        raise ValueError("q_hat_json must be a JSON object.")

    if "all_list" in raw and isinstance(raw["all_list"], list):
        return {f"{default_level:.2f}": [float(x) for x in raw["all_list"]]}

    out: dict[str, list[float]] = {}
    for key, value in raw.items():
        try:
            key_str = f"{float(key):.2f}"
        except Exception:
            continue
        if isinstance(value, list):
            out[key_str] = [float(x) for x in value]
    if not out:
        raise ValueError("q_hat_json does not contain any confidence-level lists, e.g. {'0.95': [...]} .")
    return out


def _get_q_hat_for_step(transformer: Any, step: int) -> float:
    """Lookup q_hat for current quantile level and FLUX single-stream step."""
    q_hat_dict = getattr(transformer, "cp_q_hat_dict", None)
    if not q_hat_dict:
        return 0.0

    current_level = _to_float(getattr(transformer, "current_quantile_level", 0.95), 0.95)
    key = f"{current_level:.2f}"
    q_list = q_hat_dict.get(key)

    if q_list is None:
        # Fallback to 0.95 if present; otherwise use the largest available level.
        q_list = q_hat_dict.get("0.95")
        if q_list is None:
            available = sorted(q_hat_dict.keys(), key=lambda x: float(x))
            q_list = q_hat_dict[available[-1]]

    if not q_list:
        return 0.0

    idx = min(max(int(step), 0), len(q_list) - 1)
    q_hat = _to_float(q_list[idx], 0.0)

    if getattr(transformer, "aci_clamp_q_hat_nonnegative", False):
        q_hat = max(0.0, q_hat)
    return q_hat


def _update_aci_quantile_level(transformer: Any, step: int, actual_rel_diff: float) -> None:
    """Adaptive confidence update, adapted from the WAN ACI logic to FLUX single stream."""
    old_level = _to_float(getattr(transformer, "current_quantile_level", 0.95), 0.95)
    min_q = _to_float(getattr(transformer, "aci_min_q", 0.50), 0.50)
    max_q = _to_float(getattr(transformer, "aci_max_q", 0.95), 0.95)
    q_step = _to_float(getattr(transformer, "aci_q_step", 0.05), 0.05)
    thresh = _to_float(getattr(transformer, "rel_l1_thresh", 0.6), 0.6)

    if actual_rel_diff > thresh:
        new_level = min(max_q, old_level + q_step)
        direction = "up"
    else:
        new_level = max(min_q, old_level - q_step)
        direction = "down"

    new_level = round(new_level, 2)
    transformer.current_quantile_level = new_level

    if hasattr(transformer, "q_level_history"):
        transformer.q_level_history.append({
            "step": int(step),
            "actual_rel_diff": float(actual_rel_diff),
            "threshold": float(thresh),
            "old_q": float(old_level),
            "new_q": float(new_level),
            "direction": direction,
        })



def _single_block_needs_encoder_hidden_states(block) -> bool:
    """Detect diffusers FLUX single block API version.

    Older diffusers versions expect the text and image tokens to be concatenated
    before `single_transformer_blocks` and return one concatenated tensor.
    Newer versions require `encoder_hidden_states` as a separate argument and
    return `(encoder_hidden_states, hidden_states)`.
    """
    try:
        parameters = inspect.signature(block.forward).parameters
    except (TypeError, ValueError):
        return False
    return "encoder_hidden_states" in parameters


def _run_flux_transformer_blocks(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    image_rotary_emb: torch.Tensor,
    joint_attention_kwargs: Optional[Dict[str, Any]],
    controlnet_block_samples=None,
    controlnet_single_block_samples=None,
    controlnet_blocks_repeat: bool = False,
) -> torch.Tensor:
    """Run FLUX dual-stream + single-stream blocks with diffusers-version compatibility.

    Returns only the image-token `hidden_states`, matching the tensor that is fed
    into `norm_out` and used by TeaCache as `hidden_states - ori_hidden_states`.
    """

    for index_block, block in enumerate(self.transformer_blocks):
        if torch.is_grad_enabled() and self.gradient_checkpointing:

            def create_custom_forward(module, return_dict=None):
                def custom_forward(*inputs):
                    if return_dict is not None:
                        return module(*inputs, return_dict=return_dict)
                    return module(*inputs)

                return custom_forward

            ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
            encoder_hidden_states, hidden_states = torch.utils.checkpoint.checkpoint(
                create_custom_forward(block),
                hidden_states,
                encoder_hidden_states,
                temb,
                image_rotary_emb,
                **ckpt_kwargs,
            )
        else:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        if controlnet_block_samples is not None:
            interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
            interval_control = int(np.ceil(interval_control))
            if controlnet_blocks_repeat:
                hidden_states = hidden_states + controlnet_block_samples[index_block % len(controlnet_block_samples)]
            else:
                hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

    use_new_single_block_api = (
        len(self.single_transformer_blocks) > 0
        and _single_block_needs_encoder_hidden_states(self.single_transformer_blocks[0])
    )

    if use_new_single_block_api:
        # New diffusers API: keep text/image streams separate through single blocks.
        for index_block, block in enumerate(self.single_transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:

                def create_custom_forward(module, return_dict=None):
                    def custom_forward(*inputs):
                        if return_dict is not None:
                            return module(*inputs, return_dict=return_dict)
                        return module(*inputs)

                    return custom_forward

                ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                encoder_hidden_states, hidden_states = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    image_rotary_emb,
                    **ckpt_kwargs,
                )
            else:
                encoder_hidden_states, hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            if controlnet_single_block_samples is not None:
                interval_control = len(self.single_transformer_blocks) / len(controlnet_single_block_samples)
                interval_control = int(np.ceil(interval_control))
                hidden_states = hidden_states + controlnet_single_block_samples[index_block // interval_control]

        return hidden_states

    # Old diffusers API: concatenate text/image tokens before single blocks.
    encoder_seq_len = encoder_hidden_states.shape[1]
    hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

    for index_block, block in enumerate(self.single_transformer_blocks):
        if torch.is_grad_enabled() and self.gradient_checkpointing:

            def create_custom_forward(module, return_dict=None):
                def custom_forward(*inputs):
                    if return_dict is not None:
                        return module(*inputs, return_dict=return_dict)
                    return module(*inputs)

                return custom_forward

            ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
            hidden_states = torch.utils.checkpoint.checkpoint(
                create_custom_forward(block),
                hidden_states,
                temb,
                image_rotary_emb,
                **ckpt_kwargs,
            )
        else:
            hidden_states = block(
                hidden_states=hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        if controlnet_single_block_samples is not None:
            interval_control = len(self.single_transformer_blocks) / len(controlnet_single_block_samples)
            interval_control = int(np.ceil(interval_control))
            hidden_states[:, encoder_seq_len:, ...] = (
                hidden_states[:, encoder_seq_len:, ...]
                + controlnet_single_block_samples[index_block // interval_control]
            )

    return hidden_states[:, encoder_seq_len:, ...]


def teacache_forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        return_dict: bool = True,
        controlnet_blocks_repeat: bool = False,
    ) -> Union[torch.FloatTensor, Transformer2DModelOutput]:
        """
        FLUX forward with TeaCache, calibration, and single-stream ACI support.

        Modes:
          - enable_teacache=False:
              exact FLUX transformer blocks.
          - calibration_mode=True:
              force exact computation at every step and record residual-relative-L1
              calibration rows.
          - aci_enabled=True:
              use pred_diff + stepwise q_hat[current_quantile_level][step] to
              decide skipping; update current_quantile_level online whenever an
              exact residual is computed.
          - otherwise:
              standard TeaCache behavior using only poly1d(input_diff).
        """
        raw_timestep_value = None
        if timestep is not None:
            try:
                raw_timestep_value = float(timestep.detach().flatten()[0].float().cpu().item())
            except Exception:
                raw_timestep_value = None

        if joint_attention_kwargs is not None:
            joint_attention_kwargs = joint_attention_kwargs.copy()
            lora_scale = joint_attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            scale_lora_layers(self, lora_scale)
        else:
            if joint_attention_kwargs is not None and joint_attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )

        hidden_states = self.x_embedder(hidden_states)

        timestep = timestep.to(hidden_states.dtype) * 1000
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        else:
            guidance = None

        temb = (
            self.time_text_embed(timestep, pooled_projections)
            if guidance is None
            else self.time_text_embed(timestep, guidance, pooled_projections)
        )
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        if txt_ids.ndim == 3:
            logger.warning(
                "Passing `txt_ids` 3d torch.Tensor is deprecated."
                "Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            logger.warning(
                "Passing `img_ids` 3d torch.Tensor is deprecated."
                "Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            img_ids = img_ids[0]

        ids = torch.cat((txt_ids, img_ids), dim=0)
        image_rotary_emb = self.pos_embed(ids)

        if joint_attention_kwargs is not None and "ip_adapter_image_embeds" in joint_attention_kwargs:
            ip_adapter_image_embeds = joint_attention_kwargs.pop("ip_adapter_image_embeds")
            ip_hidden_states = self.encoder_hid_proj(ip_adapter_image_embeds)
            joint_attention_kwargs.update({"ip_hidden_states": ip_hidden_states})

        enable_teacache = bool(getattr(self, "enable_teacache", False))
        calibration_mode = bool(getattr(self, "calibration_mode", False))
        aci_enabled = bool(getattr(self, "aci_enabled", False)) and bool(getattr(self, "cp_q_hat_dict", None))
        should_calc = True
        cnt = int(getattr(self, "cnt", 0))
        num_steps = int(getattr(self, "num_steps", 1))
        ret_steps = int(getattr(self, "ret_steps", 0))
        cutoff_steps = int(getattr(self, "cutoff_steps", num_steps))
        rel_l1_thresh = _to_float(getattr(self, "rel_l1_thresh", 0.6), 0.6)
        coefficients = _parse_coefficients(getattr(self, "coefficients", DEFAULT_FLUX_TEACACHE_COEFFICIENTS))

        input_l1 = 0.0
        input_prev_l1 = 0.0
        input_diff = 0.0
        pred_diff = 0.0
        q_hat = 0.0
        accumulated_after_update = _to_float(getattr(self, "accumulated_rel_l1_distance", 0.0), 0.0)

        if enable_teacache:
            inp = hidden_states.clone()
            temb_ = temb.clone()
            modulated_inp, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.transformer_blocks[0].norm1(inp, emb=temb_)

            previous_modulated_input = getattr(self, "previous_modulated_input", None)
            previous_residual_before = getattr(self, "previous_residual", None)
            has_previous_state = previous_modulated_input is not None and previous_residual_before is not None

            if previous_modulated_input is not None:
                input_l1, input_prev_l1, input_diff = _safe_relative_l1(modulated_inp, previous_modulated_input)
                pred_diff = _poly_pred(input_diff, coefficients)

            self.last_pred_diff = float(pred_diff)

            force_exact_boundary = (
                cnt == 0
                or cnt == num_steps - 1
                or cnt < ret_steps
                or cnt >= cutoff_steps
                or not has_previous_state
            )

            if calibration_mode:
                should_calc = True
            elif force_exact_boundary:
                should_calc = True
                self.accumulated_rel_l1_distance = 0.0
                accumulated_after_update = 0.0
            else:
                q_hat = _get_q_hat_for_step(self, cnt) if aci_enabled else 0.0
                increment = pred_diff + q_hat
                if getattr(self, "aci_clamp_increment_nonnegative", False):
                    increment = max(0.0, increment)

                accumulated_after_update = _to_float(getattr(self, "accumulated_rel_l1_distance", 0.0), 0.0) + increment
                self.accumulated_rel_l1_distance = float(accumulated_after_update)

                if accumulated_after_update < rel_l1_thresh:
                    should_calc = False
                else:
                    should_calc = True
                    self.accumulated_rel_l1_distance = 0.0

            self.previous_modulated_input = modulated_inp.detach().clone()

        if enable_teacache:
            if not should_calc:
                # Reuse previous full residual.
                previous_residual = getattr(self, "previous_residual", None)
                if previous_residual is None:
                    # Defensive fallback: never skip without a residual.
                    should_calc = True
                else:
                    hidden_states = hidden_states + previous_residual
                    if hasattr(self, "skipped_steps_info"):
                        self.skipped_steps_info.append({
                            "step": int(cnt),
                            "timestep": raw_timestep_value,
                            "q_level": float(_to_float(getattr(self, "current_quantile_level", 0.95), 0.95)),
                            "pred_diff": float(pred_diff),
                            "q_hat": float(q_hat),
                            "accumulated_rel_l1_distance": float(accumulated_after_update),
                        })

            if should_calc:
                ori_hidden_states = hidden_states.clone()
                previous_residual_before = getattr(self, "previous_residual", None)

                hidden_states = _run_flux_transformer_blocks(
                    self,
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                    controlnet_block_samples=controlnet_block_samples,
                    controlnet_single_block_samples=controlnet_single_block_samples,
                    controlnet_blocks_repeat=controlnet_blocks_repeat,
                )

                current_residual = hidden_states - ori_hidden_states

                if previous_residual_before is not None:
                    gt_residual_l1, prev_residual_l1, gt_diff = _safe_relative_l1(
                        current_residual,
                        previous_residual_before,
                    )
                    signed_error = gt_diff - pred_diff
                    l1_loss = abs(signed_error)
                    underestimate_cp_score = max(0.0, signed_error)

                    if calibration_mode and hasattr(self, "calibration_data"):
                        if cnt >= ret_steps and cnt < cutoff_steps:
                            self.calibration_data.append({
                                "prompt_idx": int(getattr(self, "current_prompt_idx", 0)),
                                "step": int(cnt),
                                "timestep": raw_timestep_value,
                                "flow_type": "flux_single",
                                "input_l1": float(input_l1),
                                "input_prev_l1": float(input_prev_l1),
                                "input_diff": float(input_diff),
                                "pred_diff": float(pred_diff),
                                "gt_residual_l1": float(gt_residual_l1),
                                "prev_residual_l1": float(prev_residual_l1),
                                "gt_diff": float(gt_diff),
                                "signed_error": float(signed_error),
                                "l1_loss": float(l1_loss),
                                "cp_score": float(signed_error),
                                "underestimate_cp_score": float(underestimate_cp_score),
                                "image_file": getattr(self, "current_image_file", ""),
                                "category": getattr(self, "current_category", ""),
                                "output_path": getattr(self, "current_output_path", ""),
                                "prompt": _clean_text_for_csv(getattr(self, "current_prompt", "")),
                            })

                    if aci_enabled and cnt >= ret_steps and cnt < cutoff_steps:
                        _update_aci_quantile_level(self, cnt, gt_diff)

                self.previous_residual = current_residual.detach().clone()
        else:
            hidden_states = _run_flux_transformer_blocks(
                self,
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
                controlnet_block_samples=controlnet_block_samples,
                controlnet_single_block_samples=controlnet_single_block_samples,
                controlnet_blocks_repeat=controlnet_blocks_repeat,
            )

        if enable_teacache:
            self.cnt = cnt + 1
            if self.cnt >= num_steps:
                self.cnt = 0

        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)

        if USE_PEFT_BACKEND:
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)


FluxTransformer2DModel.forward = teacache_forward

# ---------------------------
# Parallel JSON generation CLI
# ---------------------------
import argparse
import json
import math
import os
import time
import csv
import multiprocessing as mp
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def dtype_from_name(name: str):
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def parse_gpu_ids(gpus: Optional[str]) -> list[int]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script is intended for multi-GPU FLUX generation.")

    visible_count = torch.cuda.device_count()
    if gpus is None or str(gpus).strip().lower() in {"", "all"}:
        return list(range(visible_count))

    gpu_ids = [int(x.strip()) for x in str(gpus).split(",") if x.strip() != ""]
    bad = [gid for gid in gpu_ids if gid < 0 or gid >= visible_count]
    if bad:
        raise ValueError(
            f"Invalid GPU ids {bad}. There are {visible_count} visible CUDA devices. "
            "If CUDA_VISIBLE_DEVICES is set, --gpus uses the re-indexed visible ids."
        )
    return gpu_ids


def load_records(json_file: str, max_items: Optional[int] = None) -> list[dict]:
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Accept either a plain list or a wrapper dict such as {"data": [...]} / {"items": [...]}.
    if isinstance(data, dict):
        for key in ("data", "items", "annotations", "records"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of records, or a dict containing a list under data/items/annotations/records.")

    records = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            print(f"[WARN] Skip item {i}: not a JSON object", flush=True)
            continue
        if not item.get("caption"):
            print(f"[WARN] Skip item {i}: missing caption", flush=True)
            continue
        if not item.get("image_file"):
            print(f"[WARN] Skip item {i}: missing image_file", flush=True)
            continue
        if not item.get("category"):
            print(f"[WARN] Skip item {i}: missing category; using 'uncategorized'", flush=True)
            item = dict(item)
            item["category"] = "uncategorized"
        records.append(item)

    if max_items is not None:
        records = records[:max_items]
    return records


def round_to_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple) * multiple))


def size_from_aspect_ratio(aspect_ratio: Any, long_side: int, multiple: int) -> tuple[int, int]:
    """Return (height, width), using aspect_ratio = width / height."""
    try:
        ar = float(aspect_ratio)
    except (TypeError, ValueError):
        ar = 1.0
    if not math.isfinite(ar) or ar <= 0:
        ar = 1.0

    if ar >= 1.0:
        width = long_side
        height = long_side / ar
    else:
        height = long_side
        width = long_side * ar

    return round_to_multiple(height, multiple), round_to_multiple(width, multiple)


def output_path_for_item(output_dir: str, item: dict) -> Path:
    category = str(item.get("category", "uncategorized")).strip() or "uncategorized"
    image_file = str(item["image_file"])
    stem = Path(image_file).stem
    if not stem:
        stem = Path(image_file.strip("/")).stem
    if not stem:
        raise ValueError(f"Cannot derive filename stem from image_file={image_file!r}")
    return Path(output_dir) / category / f"{stem}-0.png"


def reset_teacache_state(transformer, args) -> None:
    """Reset per-image TeaCache/Calibration/ACI state."""
    enable_teacache = (not args.disable_teacache) or args.calibration

    transformer.enable_teacache = enable_teacache
    transformer.calibration_mode = bool(args.calibration)
    transformer.aci_enabled = bool(args.q_hat_json) and enable_teacache and not args.calibration and not args.disable_aci

    transformer.cnt = 0
    transformer.num_steps = args.num_inference_steps
    transformer.rel_l1_thresh = args.rel_l1_thresh
    transformer.accumulated_rel_l1_distance = 0.0
    transformer.previous_modulated_input = None
    transformer.previous_residual = None
    transformer.last_pred_diff = 0.0

    transformer.coefficients = _parse_coefficients(args.coefficients)
    transformer.ret_steps = max(0, int(args.ret_steps))
    transformer.cutoff_steps = (
        args.num_inference_steps if args.cutoff_steps is None else min(args.num_inference_steps, int(args.cutoff_steps))
    )

    transformer.current_quantile_level = round(float(args.init_q), 2)
    transformer.aci_min_q = float(args.aci_min_q)
    transformer.aci_max_q = float(args.aci_max_q)
    transformer.aci_q_step = float(args.aci_q_step)
    transformer.aci_clamp_q_hat_nonnegative = bool(args.aci_clamp_q_hat_nonnegative)
    transformer.aci_clamp_increment_nonnegative = bool(args.aci_clamp_increment_nonnegative)

    transformer.skipped_steps_info = []
    transformer.q_level_history = []
    transformer.calibration_data = []


def build_pipeline(args, gpu_id: int, device: str):
    dtype = dtype_from_name(args.torch_dtype)
    pipe = DiffusionPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=not args.show_progress_bar)

    if args.q_hat_json:
        with open(args.q_hat_json, "r", encoding="utf-8") as f:
            pipe.transformer.cp_q_hat_dict = _normalize_q_hat_dict(json.load(f), default_level=args.init_q)
        print(
            f"[GPU {gpu_id}] loaded q_hat_json={args.q_hat_json}; "
            f"levels={sorted(pipe.transformer.cp_q_hat_dict.keys())}",
            flush=True,
        )
    else:
        pipe.transformer.cp_q_hat_dict = {}

    if args.disable_cpu_offload:
        pipe.to(device)
    else:
        # Correct multi-GPU offload: every process must offload to its own GPU.
        try:
            pipe.enable_model_cpu_offload(gpu_id=gpu_id)
        except TypeError:
            try:
                pipe.enable_model_cpu_offload(device=device)
            except TypeError:
                print(
                    f"[GPU {gpu_id}] WARN: this diffusers version does not accept gpu_id/device "
                    "in enable_model_cpu_offload(); falling back to pipe.to(device).",
                    flush=True,
                )
                pipe.to(device)

    reset_teacache_state(pipe.transformer, args)
    return pipe


def append_failure(output_dir: str, gpu_id: int, original_index: int, item: dict, error: Exception) -> None:
    fail_path = Path(output_dir) / f"_failed_gpu{gpu_id}.jsonl"
    fail_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "index": original_index,
        "image_file": item.get("image_file"),
        "category": item.get("category"),
        "error": repr(error),
    }
    with open(fail_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def cuda_sync_if_available(gpu_id: int) -> None:
    """Synchronize CUDA so wall-clock timing includes queued GPU kernels."""
    if torch.cuda.is_available():
        torch.cuda.synchronize(gpu_id)


def append_timing_row(
    output_dir: str,
    worker_rank: int,
    gpu_id: int,
    row: dict,
) -> None:
    """Append per-image timing to a rank/GPU-specific CSV to avoid write conflicts."""
    timing_path = Path(output_dir) / f"_timing_rank{worker_rank}_gpu{gpu_id}.csv"
    timing_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "worker_rank",
        "gpu_id",
        "local_idx",
        "num_local_tasks",
        "original_index",
        "image_file",
        "category",
        "output_path",
        "seed",
        "width",
        "height",
        "num_inference_steps",
        "rel_l1_thresh",
        "teacache_enabled",
        "aci_enabled",
        "init_q",
        "final_q",
        "skipped_steps",
        "skip_rate_percent",
        "generation_time_sec",
        "save_time_sec",
        "total_time_sec",
    ]

    file_exists = timing_path.exists()
    with open(timing_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def append_skip_stats(
    output_dir: str,
    worker_rank: int,
    gpu_id: int,
    row: dict,
) -> None:
    """Append TeaCache/ACI skip statistics for each generated image."""
    stats_path = Path(output_dir) / f"_skip_stats_rank{worker_rank}_gpu{gpu_id}.csv"
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "worker_rank",
        "gpu_id",
        "original_index",
        "image_file",
        "category",
        "output_path",
        "total_steps",
        "skipped_steps",
        "skip_rate_percent",
        "init_q",
        "final_q",
        "q_level_history_json",
        "skipped_steps_json",
    ]

    file_exists = stats_path.exists()
    with open(stats_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def worker(worker_rank: int, gpu_id: int, tasks: list[tuple[int, dict]], args) -> None:
    torch.cuda.set_device(gpu_id)
    torch.set_grad_enabled(False)
    device = f"cuda:{gpu_id}"

    print(f"[Worker {worker_rank} | GPU {gpu_id}] loading pipeline; tasks={len(tasks)}", flush=True)
    pipe = build_pipeline(args, gpu_id=gpu_id, device=device)
    print(f"[Worker {worker_rank} | GPU {gpu_id}] pipeline ready", flush=True)

    local_calibration_data = []

    for local_idx, (original_index, item) in enumerate(tasks, start=1):
        out_path = output_path_for_item(args.output_dir, item)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and not args.overwrite and not args.calibration:
            print(f"[GPU {gpu_id}] skip existing: {out_path}", flush=True)
            continue

        # seed = args.seed + original_index
        seed = args.seed
        generator = torch.Generator(device="cpu").manual_seed(seed)

        if args.ignore_aspect_ratio:
            height, width = args.height, args.width
        else:
            height, width = size_from_aspect_ratio(
                item.get("aspect_ratio", 1.0),
                long_side=args.long_side,
                multiple=args.size_multiple,
            )

        call_kwargs = {
            "prompt": item["caption"],
            "num_inference_steps": args.num_inference_steps,
            "height": height,
            "width": width,
            "generator": generator,
        }
        if args.guidance_scale is not None:
            call_kwargs["guidance_scale"] = args.guidance_scale

        try:
            # Reset for every image. This avoids stale TeaCache state if a previous generation errors out.
            reset_teacache_state(pipe.transformer, args)
            pipe.transformer.current_prompt_idx = original_index
            pipe.transformer.current_prompt = item.get("caption", "")
            pipe.transformer.current_image_file = item.get("image_file", "")
            pipe.transformer.current_category = item.get("category", "")
            pipe.transformer.current_output_path = str(out_path)

            item_start = time.perf_counter()

            cuda_sync_if_available(gpu_id)
            gen_start = time.perf_counter()
            image = pipe(**call_kwargs).images[0]
            cuda_sync_if_available(gpu_id)
            gen_time_sec = time.perf_counter() - gen_start

            save_start = time.perf_counter()
            if args.calibration_skip_image_save:
                save_time_sec = 0.0
            else:
                image.convert("RGB").save(out_path)
                save_time_sec = time.perf_counter() - save_start

            total_time_sec = time.perf_counter() - item_start

            skipped_steps_info = list(getattr(pipe.transformer, "skipped_steps_info", []))
            q_level_history = list(getattr(pipe.transformer, "q_level_history", []))
            skipped_steps = len(skipped_steps_info)
            skip_rate_percent = (skipped_steps / args.num_inference_steps * 100.0) if args.num_inference_steps > 0 else 0.0
            final_q = float(getattr(pipe.transformer, "current_quantile_level", args.init_q))
            aci_enabled = bool(getattr(pipe.transformer, "aci_enabled", False))

            if args.calibration:
                local_calibration_data.extend(list(getattr(pipe.transformer, "calibration_data", [])))

            append_timing_row(
                args.output_dir,
                worker_rank,
                gpu_id,
                {
                    "worker_rank": worker_rank,
                    "gpu_id": gpu_id,
                    "local_idx": local_idx,
                    "num_local_tasks": len(tasks),
                    "original_index": original_index,
                    "image_file": item.get("image_file"),
                    "category": item.get("category"),
                    "output_path": str(out_path),
                    "seed": seed,
                    "width": width,
                    "height": height,
                    "num_inference_steps": args.num_inference_steps,
                    "rel_l1_thresh": args.rel_l1_thresh,
                    "teacache_enabled": ((not args.disable_teacache) or args.calibration),
                    "aci_enabled": aci_enabled,
                    "init_q": args.init_q,
                    "final_q": final_q,
                    "skipped_steps": skipped_steps,
                    "skip_rate_percent": f"{skip_rate_percent:.4f}",
                    "generation_time_sec": f"{gen_time_sec:.6f}",
                    "save_time_sec": f"{save_time_sec:.6f}",
                    "total_time_sec": f"{total_time_sec:.6f}",
                },
            )

            append_skip_stats(
                args.output_dir,
                worker_rank,
                gpu_id,
                {
                    "worker_rank": worker_rank,
                    "gpu_id": gpu_id,
                    "original_index": original_index,
                    "image_file": item.get("image_file"),
                    "category": item.get("category"),
                    "output_path": str(out_path),
                    "total_steps": args.num_inference_steps,
                    "skipped_steps": skipped_steps,
                    "skip_rate_percent": f"{skip_rate_percent:.4f}",
                    "init_q": args.init_q,
                    "final_q": final_q,
                    "q_level_history_json": json.dumps(q_level_history, ensure_ascii=False),
                    "skipped_steps_json": json.dumps(skipped_steps_info, ensure_ascii=False),
                },
            )

            status = "calibrated" if args.calibration_skip_image_save else "saved"
            print(
                f"[GPU {gpu_id}] {local_idx}/{len(tasks)} {status}: {out_path} "
                f"| seed={seed} | size={width}x{height} "
                f"| gen={gen_time_sec:.3f}s | save={save_time_sec:.3f}s | total={total_time_sec:.3f}s "
                f"| skips={skipped_steps}/{args.num_inference_steps} | q={final_q:.2f}",
                flush=True,
            )
        except Exception as exc:  # keep the other tasks running
            print(f"[GPU {gpu_id}] ERROR index={original_index}, image_file={item.get('image_file')}: {exc!r}", flush=True)
            append_failure(args.output_dir, gpu_id, original_index, item, exc)
        finally:
            if args.empty_cache_each_item:
                torch.cuda.empty_cache()

    if args.calibration:
        tmp_dir = Path(args.output_dir) / "_calibration_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = tmp_dir / f"calibration_{args.run_id}_rank{worker_rank}_gpu{gpu_id}_pid{os.getpid()}.json"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(local_calibration_data, f, ensure_ascii=False)
        print(
            f"[Worker {worker_rank} | GPU {gpu_id}] saved {len(local_calibration_data)} calibration rows to {tmp_file}",
            flush=True,
        )




def shard_tasks(records: list[dict], gpu_ids: list[int]) -> list[list[tuple[int, dict]]]:
    shards: list[list[tuple[int, dict]]] = [[] for _ in gpu_ids]
    for idx, item in enumerate(records):
        shards[idx % len(gpu_ids)].append((idx, item))
    return shards


def parse_confidence_levels(s: str) -> list[float]:
    vals = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        v = float(part)
        if not (0.0 < v < 1.0):
            raise ValueError(f"confidence level must be in (0, 1), got {v}")
        vals.append(v)
    if not vals:
        raise ValueError("No valid confidence levels.")
    return vals


def calculate_cp_quantile(scores: list[float], confidence_level: float) -> float:
    arr = np.asarray([float(x) for x in scores if np.isfinite(float(x))], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0
    q_level = min(np.ceil((n + 1) * confidence_level) / n, 1.0)
    return float(np.quantile(arr, q_level, method="higher"))


def write_calibration_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "prompt_idx",
        "step",
        "timestep",
        "flow_type",
        "input_l1",
        "input_prev_l1",
        "input_diff",
        "pred_diff",
        "gt_residual_l1",
        "prev_residual_l1",
        "gt_diff",
        "signed_error",
        "l1_loss",
        "cp_score",
        "underestimate_cp_score",
        "image_file",
        "category",
        "output_path",
        "prompt",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            out = {k: row.get(k, "") for k in fieldnames}
            out["prompt"] = _clean_text_for_csv(out.get("prompt", ""))
            writer.writerow(out)


def generate_stepwise_q_hat_from_rows(
    rows: list[dict],
    confidence_levels: list[float],
    num_inference_steps: int,
    score_col: str,
    output_json: Path,
    summary_csv: Path,
) -> dict[str, list[float]]:
    master: dict[str, list[float]] = {}
    summary_rows = []

    for conf in confidence_levels:
        key = f"{conf:.2f}"
        all_list = []
        for step in range(num_inference_steps):
            scores = [
                _to_float(r.get(score_col), 0.0)
                for r in rows
                if int(r.get("step", -1)) == step and str(r.get("flow_type", "")) == "flux_single"
            ]
            q_hat = calculate_cp_quantile(scores, conf)
            all_list.append(float(q_hat))
            finite_scores = [s for s in scores if np.isfinite(s)]
            summary_rows.append({
                "confidence_level": key,
                "step": step,
                "n": len(finite_scores),
                "q_hat": q_hat,
                "score_col": score_col,
                "score_min": min(finite_scores) if finite_scores else "",
                "score_mean": float(np.mean(finite_scores)) if finite_scores else "",
                "score_max": max(finite_scores) if finite_scores else "",
            })
        master[key] = all_list

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=4, ensure_ascii=False)

    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "confidence_level",
            "step",
            "n",
            "q_hat",
            "score_col",
            "score_min",
            "score_mean",
            "score_max",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    return master


def aggregate_calibration_results(args) -> None:
    tmp_dir = Path(args.output_dir) / "_calibration_tmp"
    tmp_files = sorted(tmp_dir.glob(f"calibration_{args.run_id}_rank*_gpu*_pid*.json"))

    all_rows = []
    for tmp_file in tmp_files:
        with open(tmp_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            all_rows.extend(data)

    all_rows.sort(key=lambda r: (int(r.get("prompt_idx", 0)), int(r.get("step", 0))))

    prefix = args.calibration_output_prefix or f"flux_seed{args.seed}_calibration"
    csv_path = Path(args.output_dir) / f"{prefix}_results.csv"
    json_path = Path(args.output_dir) / f"{prefix}_results.json"
    qhat_path = Path(args.output_dir) / f"{prefix}_stepwise_q_hat_master.json"
    qhat_summary_path = Path(args.output_dir) / f"{prefix}_stepwise_q_hat_summary.csv"

    write_calibration_csv(csv_path, all_rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2, ensure_ascii=False)

    conf_levels = parse_confidence_levels(args.calibration_confidence_levels)
    master = generate_stepwise_q_hat_from_rows(
        rows=all_rows,
        confidence_levels=conf_levels,
        num_inference_steps=args.num_inference_steps,
        score_col=args.calibration_score_col,
        output_json=qhat_path,
        summary_csv=qhat_summary_path,
    )

    if not args.keep_calibration_tmp:
        for tmp_file in tmp_files:
            try:
                tmp_file.unlink()
            except OSError:
                pass

    print("=" * 80, flush=True)
    print(f"[CALIBRATION] rows: {len(all_rows)}", flush=True)
    print(f"[CALIBRATION] CSV: {csv_path}", flush=True)
    print(f"[CALIBRATION] JSON: {json_path}", flush=True)
    print(f"[CALIBRATION] q_hat master: {qhat_path}", flush=True)
    print(f"[CALIBRATION] q_hat summary: {qhat_summary_path}", flush=True)
    print(f"[CALIBRATION] confidence levels: {list(master.keys())}", flush=True)
    print("=" * 80, flush=True)



def parse_args():
    parser = argparse.ArgumentParser(description="Parallel FLUX.1-dev + TeaCache generation from caption JSON.")
    parser.add_argument("--input_json", "--json_file", dest="input_json", required=True, help="Path to JSON list file.")
    parser.add_argument("--output_dir", required=True, help="Output root directory.")
    parser.add_argument("--model_id", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--gpus", default=None, help="Comma-separated visible GPU ids, e.g. '0,1,2,3'. Default: all visible GPUs.")

    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42, help="Fixed seed used for every item. With fixed size, initial noise is identical across prompts.")
    parser.add_argument("--guidance_scale", type=float, default=None, help="Optional; omitted by default to keep pipeline defaults.")
    parser.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")

    parser.add_argument("--rel_l1_thresh", type=float, default=0.6)
    parser.add_argument("--disable_teacache", action="store_true")
    parser.add_argument("--disable_cpu_offload", action="store_true", help="Load the whole pipeline on each GPU instead of CPU offload.")

    # TeaCache polynomial / CP calibration / ACI
    parser.add_argument("--coefficients", type=str, default=None, help="Comma-separated poly1d coefficients. Default: FLUX TeaCache coefficients.")
    parser.add_argument("--ret_steps", type=int, default=0, help="Force exact computation before this step. Default: 0 for FLUX single-stream.")
    parser.add_argument("--cutoff_steps", type=int, default=None, help="Force exact computation at and after this step. Default: num_inference_steps.")

    parser.add_argument("--calibration", action="store_true", help="Force exact computation at every step and collect residual calibration data.")
    parser.add_argument("--calibration_skip_image_save", action="store_true", help="In calibration mode, do not save decoded PNG images.")
    parser.add_argument("--calibration_output_prefix", type=str, default=None)
    parser.add_argument("--calibration_confidence_levels", type=str, default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95")
    parser.add_argument("--calibration_score_col", type=str, default="cp_score", choices=["cp_score", "underestimate_cp_score", "l1_loss"])

    parser.add_argument("--q_hat_json", type=str, default=None, help="Master q_hat JSON, e.g. {'0.95': [...]} . Enables ACI unless --calibration is set.")
    parser.add_argument("--init_q", type=float, default=0.95)
    parser.add_argument("--aci_min_q", type=float, default=0.50)
    parser.add_argument("--aci_max_q", type=float, default=0.95)
    parser.add_argument("--aci_q_step", type=float, default=0.05)
    parser.add_argument("--disable_aci", action="store_true")
    parser.add_argument("--aci_clamp_q_hat_nonnegative", action="store_true")
    parser.add_argument("--aci_clamp_increment_nonnegative", action="store_true")

    parser.add_argument("--long_side", type=int, default=1024, help="Long side used when JSON aspect_ratio is enabled.")
    parser.add_argument("--size_multiple", type=int, default=16, help="Round height/width to this multiple.")
    parser.add_argument("--ignore_aspect_ratio", action="store_true", help="Ignore JSON aspect_ratio and use --height/--width.")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max_items", type=int, default=None, help="Optional debugging limit.")
    parser.add_argument("--show_progress_bar", action="store_true", help="Show diffusers progress bars; hidden by default for multi-process logs.")
    parser.add_argument("--empty_cache_each_item", action="store_true")
    parser.add_argument("--keep_calibration_tmp", action="store_true")
    args = parser.parse_args()

    if args.calibration and args.disable_teacache:
        print("[WARN] --calibration requires the instrumented TeaCache forward; ignoring --disable_teacache for calibration.", flush=True)
    if args.q_hat_json and not Path(args.q_hat_json).exists():
        raise FileNotFoundError(f"--q_hat_json does not exist: {args.q_hat_json}")
    if args.init_q < args.aci_min_q or args.init_q > args.aci_max_q:
        raise ValueError("--init_q must be within [--aci_min_q, --aci_max_q].")
    return args


def main() -> None:
    args = parse_args()
    args.run_id = f"{int(time.time())}_{os.getpid()}"
    records = load_records(args.input_json, max_items=args.max_items)
    if not records:
        raise RuntimeError("No valid records found in input JSON.")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    gpu_ids = parse_gpu_ids(args.gpus)
    gpu_ids = gpu_ids[: min(len(gpu_ids), len(records))]
    shards = shard_tasks(records, gpu_ids)

    print(f"Total valid records: {len(records)}", flush=True)
    print(f"Using GPUs: {gpu_ids}", flush=True)
    for gpu_id, shard in zip(gpu_ids, shards):
        print(f"  GPU {gpu_id}: {len(shard)} items", flush=True)

    if len(gpu_ids) == 1:
        worker(0, gpu_ids[0], shards[0], args)
        if args.calibration:
            aggregate_calibration_results(args)
        return

    ctx = mp.get_context("spawn")
    processes = []
    for rank, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
        p = ctx.Process(target=worker, args=(rank, gpu_id, shard, args), daemon=False)
        p.start()
        processes.append(p)

    failed = False
    for p in processes:
        p.join()
        if p.exitcode != 0:
            failed = True
            print(f"[MAIN] Worker pid={p.pid} exited with code {p.exitcode}", flush=True)

    if failed:
        raise RuntimeError("At least one worker process failed. Check logs and _failed_gpu*.jsonl files if present.")

    if args.calibration:
        aggregate_calibration_results(args)


if __name__ == "__main__":
    main()
