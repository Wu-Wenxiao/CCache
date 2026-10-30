from typing import Any, Dict, Optional, Union
from diffusers import DiffusionPipeline
from diffusers.models import FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, is_torch_version, logging, scale_lora_layers, unscale_lora_layers
import torch
import numpy as np
import inspect


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

# TeaCache polynomial used by the original FLUX TeaCache snippet. It maps the
# relative L1 drift of the first block's modulated input to the predicted
# relative L1 drift of the transformer residual.
DEFAULT_FLUX_TEACACHE_COEFFICIENTS = [
    4.98651651e02,
    -2.83781631e02,
    5.58554382e01,
    -3.82021401e00,
    2.64230861e-01,
]


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(value):
        return default
    return value


def tensor_delta_l1_stats(current: torch.Tensor, previous: torch.Tensor, eps: float = 1e-12) -> tuple[float, float, float]:
    """Return raw mean L1 delta, previous mean L1 norm, and relative L1 delta."""
    with torch.no_grad():
        # Keep the computation on GPU and only move scalar results to CPU.
        diff_l1 = (current.detach() - previous.detach()).abs().mean()
        prev_l1 = previous.detach().abs().mean()
        rel_l1 = diff_l1 / prev_l1.clamp_min(eps)
    return (
        float(diff_l1.float().cpu().item()),
        float(prev_l1.float().cpu().item()),
        float(rel_l1.float().cpu().item()),
    )


def parse_poly_coefficients(text: Optional[str]) -> list[float]:
    if text is None or str(text).strip() == "":
        return list(DEFAULT_FLUX_TEACACHE_COEFFICIENTS)

    raw = str(text).strip()
    # Accept either JSON-style list or comma/space-separated floats.
    if raw.startswith("["):
        import json

        values = json.loads(raw)
    else:
        values = raw.replace(",", " ").split()

    coeffs = [float(x) for x in values]
    if len(coeffs) == 0:
        raise ValueError("--poly_coefficients cannot be empty")
    return coeffs


def _single_block_needs_encoder_hidden_states(block) -> bool:
    """Return True for newer diffusers FLUX single blocks.

    Older diffusers versions define FluxSingleTransformerBlock.forward as:
        forward(hidden_states, temb, image_rotary_emb, joint_attention_kwargs)
    and expect `hidden_states` to already be concat(text, image).

    Newer diffusers versions define it as:
        forward(hidden_states, encoder_hidden_states, temb, image_rotary_emb, joint_attention_kwargs)
    and do concat/split internally.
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
    """Run the original FLUX transformer block stack without TeaCache skipping.

    This helper is intentionally version-adaptive. diffusers changed
    FluxSingleTransformerBlock.forward from the old concat-only API to a newer
    API that requires `encoder_hidden_states`. The calibration path must match
    the installed diffusers implementation exactly; otherwise residuals are not
    comparable to the real model forward.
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

    # diffusers compatibility:
    # - Newer FluxSingleTransformerBlock: pass image hidden_states and text
    #   encoder_hidden_states separately; block returns both.
    # - Older FluxSingleTransformerBlock: concatenate text+image here; block
    #   returns the concatenated sequence.
    use_new_single_block_api = (
        len(self.single_transformer_blocks) > 0
        and _single_block_needs_encoder_hidden_states(self.single_transformer_blocks[0])
    )

    if use_new_single_block_api:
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


def _append_flux_calibration_record(
    self,
    *,
    step_index: int,
    raw_timestep: Optional[float],
    input_diff: float,
    input_l1: float,
    input_prev_l1: float,
    current_residual: torch.Tensor,
    previous_residual: Optional[torch.Tensor],
) -> None:
    """Record the poly1d prediction and the true residual-to-residual L1 target."""

    if previous_residual is None:
        return

    start_step = int(getattr(self, "calibration_start_step", 1))
    end_step = getattr(self, "calibration_end_step", None)
    if end_step is None:
        end_step = int(getattr(self, "num_steps", 0))
    else:
        end_step = int(end_step)

    if step_index < start_step or step_index >= end_step:
        return

    raw_residual_l1, prev_residual_l1, gt_diff = tensor_delta_l1_stats(current_residual, previous_residual)
    coeffs = list(getattr(self, "coefficients", DEFAULT_FLUX_TEACACHE_COEFFICIENTS))
    pred_diff = _to_float(np.poly1d(coeffs)(input_diff))
    signed_error = gt_diff - pred_diff
    l1_loss = abs(signed_error)
    cp_score = signed_error
    underestimate_cp_score = max(0.0, signed_error)

    if not hasattr(self, "calibration_data") or self.calibration_data is None:
        self.calibration_data = []

    self.calibration_data.append(
        {
            "prompt_idx": int(getattr(self, "current_prompt_idx", -1)),
            "step": int(step_index),
            "timestep": raw_timestep,
            "flow_type": getattr(self, "calibration_flow_type", "flux_single"),
            "input_l1": input_l1,
            "input_prev_l1": input_prev_l1,
            "input_diff": input_diff,
            "pred_diff": pred_diff,
            "gt_residual_l1": raw_residual_l1,
            "prev_residual_l1": prev_residual_l1,
            "gt_diff": gt_diff,
            "signed_error": signed_error,
            "l1_loss": l1_loss,
            "cp_score": cp_score,
            "underestimate_cp_score": underestimate_cp_score,
            "image_file": getattr(self, "current_image_file", ""),
            "category": getattr(self, "current_category", ""),
            "output_path": getattr(self, "current_output_path", ""),
            "prompt": getattr(self, "current_prompt", ""),
        }
    )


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
    """FLUX forward with two modes:

    1. Normal TeaCache mode: optionally skips block computation using the previous residual.
    2. Calibration mode: never skips; records poly1d(input_diff) vs true residual L1 drift.
    """

    if joint_attention_kwargs is not None:
        joint_attention_kwargs = joint_attention_kwargs.copy()
        lora_scale = joint_attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0

    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)
    else:
        if joint_attention_kwargs is not None and joint_attention_kwargs.get("scale", None) is not None:
            logger.warning("Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective.")

    raw_timestep = None
    if timestep is not None:
        raw_timestep = float(timestep.detach().flatten()[0].float().cpu().item())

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
    calibration_mode = bool(getattr(self, "enable_teacache_calibration", False))
    use_cache_logic = enable_teacache or calibration_mode

    if use_cache_logic:
        step_index = int(getattr(self, "cnt", 0))
        num_steps = int(getattr(self, "num_steps", 0))
        if num_steps <= 0:
            num_steps = 1

        modulated_inp, *_ = self.transformer_blocks[0].norm1(hidden_states.clone(), emb=temb.clone())
        previous_modulated_input = getattr(self, "previous_modulated_input", None)
        if previous_modulated_input is None:
            input_l1 = 0.0
            input_prev_l1 = 0.0
            input_diff = 0.0
        else:
            input_l1, input_prev_l1, input_diff = tensor_delta_l1_stats(modulated_inp, previous_modulated_input)

        if calibration_mode:
            # Important: calibration must compute the true residual at every step.
            should_calc = True
        elif step_index == 0 or step_index == num_steps - 1:
            should_calc = True
            self.accumulated_rel_l1_distance = 0.0
        else:
            coeffs = list(getattr(self, "coefficients", DEFAULT_FLUX_TEACACHE_COEFFICIENTS))
            pred_diff = _to_float(np.poly1d(coeffs)(input_diff))
            self.accumulated_rel_l1_distance = float(getattr(self, "accumulated_rel_l1_distance", 0.0)) + pred_diff
            if self.accumulated_rel_l1_distance < float(getattr(self, "rel_l1_thresh", 0.6)):
                should_calc = False
            else:
                should_calc = True
                self.accumulated_rel_l1_distance = 0.0

        self.previous_modulated_input = modulated_inp.detach().clone()
        self.cnt = step_index + 1
        if self.cnt >= num_steps:
            self.cnt = 0
    else:
        should_calc = True
        step_index = int(getattr(self, "cnt", 0))
        input_l1 = 0.0
        input_prev_l1 = 0.0
        input_diff = 0.0

    if use_cache_logic:
        previous_residual = getattr(self, "previous_residual", None)
        if (not should_calc) and previous_residual is not None:
            hidden_states = hidden_states + previous_residual
        else:
            ori_hidden_states = hidden_states.clone()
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

            if calibration_mode:
                _append_flux_calibration_record(
                    self,
                    step_index=step_index,
                    raw_timestep=raw_timestep,
                    input_diff=input_diff,
                    input_l1=input_l1,
                    input_prev_l1=input_prev_l1,
                    current_residual=current_residual,
                    previous_residual=previous_residual,
                )
                self.previous_residual = current_residual.detach().clone()
            else:
                self.previous_residual = current_residual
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

    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (output,)

    return Transformer2DModelOutput(sample=output)


FluxTransformer2DModel.forward = teacache_forward

# ---------------------------
# Parallel JSON generation + calibration CLI
# ---------------------------
import argparse
import csv
import glob
import json
import math
import multiprocessing as mp
import os
import uuid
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
    return Path(output_dir) / category / f"{stem}-0.jpg"


def reset_teacache_state(
    transformer,
    *,
    num_inference_steps: int,
    rel_l1_thresh: float,
    enable_teacache: bool,
    calibration_mode: bool,
    coefficients: list[float],
    calibration_start_step: int,
    calibration_end_step: Optional[int],
    current_prompt_idx: int = -1,
    current_prompt: str = "",
    current_image_file: str = "",
    current_category: str = "",
    current_output_path: str = "",
) -> None:
    # Use instance attributes so each worker/pipeline has independent cache state.
    transformer.enable_teacache = enable_teacache
    transformer.enable_teacache_calibration = calibration_mode
    transformer.cnt = 0
    transformer.num_steps = num_inference_steps
    transformer.rel_l1_thresh = rel_l1_thresh
    transformer.coefficients = list(coefficients)
    transformer.accumulated_rel_l1_distance = 0.0
    transformer.previous_modulated_input = None
    transformer.previous_residual = None

    transformer.calibration_start_step = calibration_start_step
    transformer.calibration_end_step = calibration_end_step if calibration_end_step is not None else num_inference_steps
    transformer.calibration_flow_type = "flux_single"
    if calibration_mode and not hasattr(transformer, "calibration_data"):
        transformer.calibration_data = []

    transformer.current_prompt_idx = current_prompt_idx
    transformer.current_prompt = current_prompt
    transformer.current_image_file = current_image_file
    transformer.current_category = current_category
    transformer.current_output_path = current_output_path


def build_pipeline(args, gpu_id: int, device: str):
    dtype = dtype_from_name(args.torch_dtype)
    pipe = DiffusionPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=not args.show_progress_bar)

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

    if args.calibration:
        pipe.transformer.calibration_data = []

    reset_teacache_state(
        pipe.transformer,
        num_inference_steps=args.num_inference_steps,
        rel_l1_thresh=args.rel_l1_thresh,
        enable_teacache=not args.disable_teacache,
        calibration_mode=args.calibration,
        coefficients=args.poly_coefficients_values,
        calibration_start_step=args.calibration_start_step,
        calibration_end_step=args.calibration_end_step,
    )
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


def calibration_tmp_path(args, worker_rank: int, gpu_id: int) -> Path:
    tmp_dir = Path(args.output_dir) / "_calibration_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return tmp_dir / f"calibration_{args.calibration_run_id}_rank{worker_rank}_gpu{gpu_id}_pid{os.getpid()}.json"


def worker(worker_rank: int, gpu_id: int, tasks: list[tuple[int, dict]], args) -> None:
    torch.cuda.set_device(gpu_id)
    torch.set_grad_enabled(False)
    device = f"cuda:{gpu_id}"

    print(f"[Worker {worker_rank} | GPU {gpu_id}] loading pipeline; tasks={len(tasks)}", flush=True)
    pipe = build_pipeline(args, gpu_id=gpu_id, device=device)
    print(f"[Worker {worker_rank} | GPU {gpu_id}] pipeline ready", flush=True)

    for local_idx, (original_index, item) in enumerate(tasks, start=1):
        out_path = output_path_for_item(args.output_dir, item)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # In calibration mode, do not skip existing images, because the goal is to
        # collect residual statistics for every JSON row.
        if (not args.calibration) and out_path.exists() and not args.overwrite:
            print(f"[GPU {gpu_id}] skip existing: {out_path}", flush=True)
            continue

        seed = args.seed if args.same_seed_for_all else args.seed + original_index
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
        if args.calibration and args.calibration_skip_image_save:
            # Avoid VAE decoding/saving when only calibration statistics are needed.
            call_kwargs["output_type"] = "latent"

        calibration_len_before = len(getattr(pipe.transformer, "calibration_data", [])) if args.calibration else 0

        try:
            reset_teacache_state(
                pipe.transformer,
                num_inference_steps=args.num_inference_steps,
                rel_l1_thresh=args.rel_l1_thresh,
                enable_teacache=not args.disable_teacache,
                calibration_mode=args.calibration,
                coefficients=args.poly_coefficients_values,
                calibration_start_step=args.calibration_start_step,
                calibration_end_step=args.calibration_end_step,
                current_prompt_idx=original_index,
                current_prompt=item["caption"],
                current_image_file=str(item.get("image_file", "")),
                current_category=str(item.get("category", "")),
                current_output_path=str(out_path),
            )

            result = pipe(**call_kwargs)
            save_image = not (args.calibration and args.calibration_skip_image_save)
            if save_image:
                if out_path.exists() and not args.overwrite and args.calibration:
                    print(f"[GPU {gpu_id}] calibrated existing target without overwriting image: {out_path}", flush=True)
                else:
                    image = result.images[0]
                    image.convert("RGB").save(out_path, quality=args.jpeg_quality)
                    print(
                        f"[GPU {gpu_id}] {local_idx}/{len(tasks)} saved: {out_path} "
                        f"| seed={seed} | size={width}x{height}",
                        flush=True,
                    )
            else:
                print(
                    f"[GPU {gpu_id}] {local_idx}/{len(tasks)} calibrated: "
                    f"index={original_index} | seed={seed} | size={width}x{height}",
                    flush=True,
                )
        except Exception as exc:  # keep the other tasks running
            if args.calibration and hasattr(pipe.transformer, "calibration_data"):
                # Drop partial rows from an interrupted/failed generation.
                del pipe.transformer.calibration_data[calibration_len_before:]
            print(f"[GPU {gpu_id}] ERROR index={original_index}, image_file={item.get('image_file')}: {exc!r}", flush=True)
            append_failure(args.output_dir, gpu_id, original_index, item, exc)
        finally:
            if args.empty_cache_each_item:
                torch.cuda.empty_cache()

    if args.calibration:
        tmp_path = calibration_tmp_path(args, worker_rank, gpu_id)
        local_data = getattr(pipe.transformer, "calibration_data", [])
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(local_data, f, ensure_ascii=False)
        print(f"[Worker {worker_rank} | GPU {gpu_id}] saved {len(local_data)} calibration rows to {tmp_path}", flush=True)


def shard_tasks(records: list[dict], gpu_ids: list[int]) -> list[list[tuple[int, dict]]]:
    shards: list[list[tuple[int, dict]]] = [[] for _ in gpu_ids]
    for idx, item in enumerate(records):
        shards[idx % len(gpu_ids)].append((idx, item))
    return shards


def calculate_q_hat(scores_array, alpha: float) -> float:
    n = len(scores_array)
    if n == 0:
        return 0.0
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores_array, q_level, method="higher"))


def aggregate_calibration_results(args) -> None:
    tmp_pattern = str(Path(args.output_dir) / "_calibration_tmp" / f"calibration_{args.calibration_run_id}_rank*_gpu*_pid*.json")
    tmp_files = sorted(glob.glob(tmp_pattern))

    all_data = []
    for tmp_file in tmp_files:
        with open(tmp_file, "r", encoding="utf-8") as f:
            all_data.extend(json.load(f))

    all_data.sort(key=lambda d: (int(d.get("prompt_idx", -1)), int(d.get("step", -1)), float(d.get("timestep") or 0.0)))

    csv_path = Path(args.calibration_csv) if args.calibration_csv else Path(args.output_dir) / f"flux_seed{args.seed}_calibration_results.csv"
    json_path = Path(args.calibration_json) if args.calibration_json else Path(args.output_dir) / f"flux_seed{args.seed}_calibration_results.json"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    preferred_fields = [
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
    extra_fields = sorted({k for row in all_data for k in row.keys()} - set(preferred_fields))
    fieldnames = preferred_fields + extra_fields

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_data)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    if args.keep_calibration_tmp:
        print(f"[MAIN] Kept calibration tmp files under {Path(args.output_dir) / '_calibration_tmp'}", flush=True)
    else:
        for tmp_file in tmp_files:
            try:
                os.remove(tmp_file)
            except OSError:
                pass

    cp_scores = np.array([float(d["cp_score"]) for d in all_data if "cp_score" in d], dtype=np.float64)
    l1_losses = np.array([float(d["l1_loss"]) for d in all_data if "l1_loss" in d], dtype=np.float64)
    gt_diffs = np.array([float(d["gt_diff"]) for d in all_data if "gt_diff" in d], dtype=np.float64)
    pred_diffs = np.array([float(d["pred_diff"]) for d in all_data if "pred_diff" in d], dtype=np.float64)

    print("\n" + "=" * 72, flush=True)
    print("FLUX TeaCache calibration results", flush=True)
    print("=" * 72, flush=True)
    print(f"Rows                 : {len(all_data)}", flush=True)
    print(f"CSV                  : {csv_path}", flush=True)
    print(f"JSON                 : {json_path}", flush=True)
    if len(all_data) == 0:
        print("No calibration rows collected. Check --calibration_start_step/--calibration_end_step and failed logs.", flush=True)
        print("=" * 72 + "\n", flush=True)
        return

    print(f"gt_diff mean/max     : {gt_diffs.mean():.8f} / {gt_diffs.max():.8f}", flush=True)
    print(f"pred_diff mean/max   : {pred_diffs.mean():.8f} / {pred_diffs.max():.8f}", flush=True)
    print(f"|gt-pred| mean/max   : {l1_losses.mean():.8f} / {l1_losses.max():.8f}", flush=True)
    print(f"CP score mean/max    : {cp_scores.mean():.8f} / {cp_scores.max():.8f}", flush=True)
    print(f"q_hat 90% CP         : {calculate_q_hat(cp_scores, 0.10):.8f}", flush=True)
    print(f"q_hat 95% CP         : {calculate_q_hat(cp_scores, 0.05):.8f}", flush=True)
    print("=" * 72 + "\n", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Parallel FLUX.1-dev + TeaCache generation/calibration from caption JSON.")
    parser.add_argument("--input_json", "--json_file", dest="input_json", required=True, help="Path to JSON list file.")
    parser.add_argument("--output_dir", required=True, help="Output root directory.")
    parser.add_argument("--model_id", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--gpus", default=None, help="Comma-separated visible GPU ids, e.g. '0,1,2,3'. Default: all visible GPUs.")

    parser.add_argument("--num_inference_steps", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42, help="Per-item seed is seed + item_index unless --same_seed_for_all is set.")
    parser.add_argument("--same_seed_for_all", action="store_true", help="Use exactly --seed for every JSON row.")
    parser.add_argument("--guidance_scale", type=float, default=None, help="Optional; omitted by default to keep pipeline defaults.")
    parser.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")

    parser.add_argument("--rel_l1_thresh", type=float, default=0.6)
    parser.add_argument("--disable_teacache", action="store_true")
    parser.add_argument("--disable_cpu_offload", action="store_true", help="Load the whole pipeline on each GPU instead of CPU offload.")
    parser.add_argument(
        "--poly_coefficients",
        type=str,
        default=None,
        help="Polynomial coefficients, highest degree first. Accepts JSON list or comma/space-separated floats. Default: FLUX TeaCache coefficients.",
    )

    parser.add_argument("--calibration", action="store_true", help="Force full computation at every step and record TeaCache poly1d calibration statistics.")
    parser.add_argument("--calibration_start_step", type=int, default=1, help="Inclusive denoising step index for recording. Step 0 has no previous residual.")
    parser.add_argument("--calibration_end_step", type=int, default=None, help="Exclusive denoising step index for recording. Default: num_inference_steps.")
    parser.add_argument("--calibration_csv", type=str, default=None, help="Optional output CSV path for merged calibration rows.")
    parser.add_argument("--calibration_json", type=str, default=None, help="Optional output JSON path for merged calibration rows.")
    parser.add_argument("--calibration_skip_image_save", action="store_true", help="In calibration mode, request latent output and do not save generated JPEGs.")
    parser.add_argument("--keep_calibration_tmp", action="store_true", help="Keep per-worker temporary calibration JSON files.")

    parser.add_argument("--long_side", type=int, default=1024, help="Long side used when JSON aspect_ratio is enabled.")
    parser.add_argument("--size_multiple", type=int, default=16, help="Round height/width to this multiple.")
    parser.add_argument("--ignore_aspect_ratio", action="store_true", help="Ignore JSON aspect_ratio and use --height/--width.")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)

    parser.add_argument("--jpeg_quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max_items", type=int, default=None, help="Optional debugging limit.")
    parser.add_argument("--show_progress_bar", action="store_true", help="Show diffusers progress bars; hidden by default for multi-process logs.")
    parser.add_argument("--empty_cache_each_item", action="store_true")
    args = parser.parse_args()

    args.poly_coefficients_values = parse_poly_coefficients(args.poly_coefficients)
    if args.calibration_end_step is not None and args.calibration_end_step <= args.calibration_start_step:
        raise ValueError("--calibration_end_step must be greater than --calibration_start_step")
    args.calibration_run_id = uuid.uuid4().hex[:12]
    return args


def main() -> None:
    args = parse_args()
    records = load_records(args.input_json, max_items=args.max_items)
    if not records:
        raise RuntimeError("No valid records found in input JSON.")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    gpu_ids = parse_gpu_ids(args.gpus)
    gpu_ids = gpu_ids[: min(len(gpu_ids), len(records))]
    shards = shard_tasks(records, gpu_ids)

    print(f"Total valid records: {len(records)}", flush=True)
    print(f"Using GPUs: {gpu_ids}", flush=True)
    print(f"Calibration mode: {args.calibration}", flush=True)
    if args.calibration:
        print(f"Calibration run id: {args.calibration_run_id}", flush=True)
        print(f"Poly coefficients: {args.poly_coefficients_values}", flush=True)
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
