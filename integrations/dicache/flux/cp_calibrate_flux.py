"""CP calibration for DiCache on FLUX (single-stream, guidance-embed).

Pipeline (per prompt, per inference step):
  - Run the full FluxTransformer2DModel without caching (no skip).
  - After the first `probe_depth` double-stream blocks, snapshot `probe_x`
    (the shallow-layer probe output that DiCache uses as its indicator at
    inference time, see DiCache/FLUX/run_flux_dicache.py).
  - After all blocks (double + single, with encoder slicing), compute
    `current_residual = x_after_all_blocks - x_before_blocks` -- this is the
    quantity DiCache caches into `self.previous_residual`.
  - Record:
       delta_y         = L1_rel(probe_x_t, probe_x_{t-1})       # predictor
       delta_residual  = L1_rel(residual_t, residual_{t-1})     # ground truth
       cp_score        = delta_residual - delta_y

Why this schema:
  DiCache's accumulator is driven by `delta_y` (probe L1-rel), so delta_y plays
  the role of pred_diff and delta_residual is the ground truth. CP takes the
  per-step (1-alpha) quantile of (gt - pred), giving a safety margin q_t we ADD
  to the accumulator at inference time:  accumulated += delta_y + q_t.

Single-stream note (FLUX vs WAN):
  FLUX is a single-stream model: CFG is folded into a `guidance` scalar passed
  into the time embedding, so each diffusion step calls the transformer ONCE.
  `cnt` therefore walks 0..num_inference_steps-1 (no x2). The CSV has no
  flow_type column and previous_probe / previous_residual are single tensors
  (not [None, None] lists).

Three-space alignment (DESIGN_DOC.md SS4.2):
  `delta_residual` MUST be measured on the tensor DiCache CACHES, which is
  `x_after_all_blocks - x_before_blocks` (matching the cache-hit branch's
  `hidden_states += self.previous_residual`). Measuring the post-norm/proj_out
  output instead would inject a t-dependent bias and break CP coverage.
"""

import argparse
import csv
import glob
import json
import logging
import os
import random
import sys
import warnings
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.multiprocessing as mp

warnings.filterwarnings("ignore")

from diffusers import FluxPipeline
from diffusers.models import FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import (
    USE_PEFT_BACKEND,
    is_torch_version,
    scale_lora_layers,
    unscale_lora_layers,
)


# =========================================================================
# Calibration forward: NEVER skips. Always runs every double + single block,
# snapshots probe output after `probe_depth` double blocks, records per-step
# L1-rel of the probe output (delta_y, the DiCache indicator) and of the full
# residual (delta_residual, the cached quantity's true drift).
# =========================================================================
def dicache_forward_calibration(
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
    if joint_attention_kwargs is not None:
        joint_attention_kwargs = joint_attention_kwargs.copy()
        lora_scale = joint_attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0
    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)

    hidden_states = self.x_embedder(hidden_states)

    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = (
        self.time_text_embed(timestep, pooled_projections)
        if guidance is None
        else self.time_text_embed(timestep, guidance, pooled_projections)
    )
    encoder_hidden_states = self.context_embedder(encoder_hidden_states)

    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    ids = torch.cat((txt_ids, img_ids), dim=0)
    image_rotary_emb = self.pos_embed(ids)

    if joint_attention_kwargs is not None and "ip_adapter_image_embeds" in joint_attention_kwargs:
        ip_adapter_image_embeds = joint_attention_kwargs.pop("ip_adapter_image_embeds")
        ip_hidden_states = self.encoder_hid_proj(ip_adapter_image_embeds)
        joint_attention_kwargs.update({"ip_hidden_states": ip_hidden_states})

    # ------------------------------------------------------------------
    # Calibration probe: run all blocks. Snapshot probe output after the
    # first `probe_depth` double-stream blocks. probe_x matches `test_x` in
    # run_flux_dicache.py's inference probe path.
    # ------------------------------------------------------------------
    ori_hidden_states = hidden_states.clone()  # blocks-input snapshot (residual start)
    probe_x: Optional[torch.Tensor] = None

    for index_block, block in enumerate(self.transformer_blocks):
        encoder_hidden_states, hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb=temb,
            image_rotary_emb=image_rotary_emb,
            joint_attention_kwargs=joint_attention_kwargs,
        )
        if index_block == self.probe_depth - 1:
            # Clone: probe_x is needed AFTER the loop for L1-rel; without
            # clone hidden_states keeps mutating and probe_x would alias the
            # post-all-blocks tensor.
            probe_x = hidden_states.clone()
        if controlnet_block_samples is not None:
            interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
            interval_control = int(np.ceil(interval_control))
            if controlnet_blocks_repeat:
                hidden_states = (
                    hidden_states + controlnet_block_samples[index_block % len(controlnet_block_samples)]
                )
            else:
                hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

    # diffusers 0.36 FLUX: single blocks take encoder_hidden_states as a
    # separate input and return (encoder_hidden_states, hidden_states) -- no
    # more cat-then-slice. Image tokens stay in `hidden_states` throughout.
    for index_block, block in enumerate(self.single_transformer_blocks):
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
            hidden_states = (
                hidden_states + controlnet_single_block_samples[index_block // interval_control]
            )

    full_hidden_states = hidden_states  # kept for clarity
    current_residual = full_hidden_states - ori_hidden_states  # the cached quantity

    # delta_y: probe L1-rel (DiCache indicator). None on the first step.
    delta_y = None
    if self.previous_probe_states is not None and probe_x is not None:
        denom = self.previous_probe_states.abs().mean()
        if denom.item() > 0:
            delta_y = (
                (probe_x - self.previous_probe_states).abs().mean() / denom
            ).cpu().item()
    self.previous_probe_states = probe_x

    # delta_residual: full-residual L1-rel (ground truth on the cached space).
    delta_residual = None
    if self.previous_residual is not None:
        denom = self.previous_residual.abs().mean()
        if denom.item() > 0:
            delta_residual = (
                (current_residual - self.previous_residual).abs().mean() / denom
            ).cpu().item()
    self.previous_residual = current_residual.detach()

    # Record once both rels are defined (i.e., step >= 2 of this prompt).
    if delta_y is not None and delta_residual is not None:
        self.calibration_data.append(
            {
                "prompt_idx": getattr(self, "current_prompt_idx", 0),
                "step": int(self.cnt),
                "delta_y": float(delta_y),
                "delta_residual": float(delta_residual),
                "cp_score": float(delta_residual - delta_y),
                "category": getattr(self, "current_category", ""),
                "prompt": getattr(self, "current_prompt", ""),
            }
        )

    # Standard head + proj_out (unchanged from original Flux forward).
    hidden_states = self.norm_out(full_hidden_states, temb)
    output = self.proj_out(hidden_states)

    self.cnt += 1
    if self.cnt >= self.num_steps:
        # Defensive reset; the worker also resets per-prompt before each call.
        self.cnt = 0

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


# =========================================================================
# Per-GPU worker (mp.spawn). Each worker handles a stride-sharded slice of
# prompts; rank 0 takes prompts 0, world_size, 2*world_size, ...
# =========================================================================
def worker(rank: int, world_size: int, args, prompts_list: list):
    device = rank
    torch.cuda.set_device(device)

    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s][rank0] %(levelname)s: %(message)s",
            handlers=[logging.StreamHandler(sys.stdout)],
            force=True,
        )
    else:
        logging.basicConfig(level=logging.ERROR)

    local_entries = [p for i, p in enumerate(prompts_list) if i % world_size == rank]
    local_indices = [i for i in range(len(prompts_list)) if i % world_size == rank]
    logging.info(f"[rank={rank}] handling {len(local_entries)}/{len(prompts_list)} prompts")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    pipeline = FluxPipeline.from_pretrained(args.ckpt_dir, torch_dtype=dtype)
    pipeline.to(f"cuda:{device}")

    # Install calibration forward + state on the transformer class.
    cls = pipeline.transformer.__class__
    cls.forward = dicache_forward_calibration
    cls.num_steps = args.num_inference_steps
    cls.probe_depth = args.probe_depth
    pipeline.transformer.calibration_data = []

    for local_i, (p_idx, entry) in enumerate(zip(local_indices, local_entries)):
        if isinstance(entry, dict):
            current_prompt = entry["prompt"]
            current_category = entry.get("category", "")
        else:
            current_prompt = str(entry)
            current_category = ""
        logging.info(
            f"[rank={rank}] [{local_i + 1}/{len(local_entries)}] "
            f"global idx={p_idx} cat={current_category!r}: {current_prompt[:60]}"
        )

        # Per-prompt state reset (instance attrs shadow class attrs).
        pipeline.transformer.cnt = 0
        pipeline.transformer.previous_probe_states = None
        pipeline.transformer.previous_residual = None
        pipeline.transformer.current_prompt_idx = p_idx
        pipeline.transformer.current_prompt = current_prompt
        pipeline.transformer.current_category = current_category

        # CP exchangeability: each prompt gets a DIFFERENT noise (seed=-1
        # picks a fresh random seed; seed>=0 picks base_seed + p_idx).
        if args.base_seed >= 0:
            seed = args.base_seed + p_idx
        else:
            seed = random.randint(0, 2**31 - 1)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        _ = pipeline(
            current_prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
            max_sequence_length=args.max_sequence_length,
            generator=generator,
            output_type="pil",
        ).images[0]

    tmp_file = os.path.join(
        args.output_dir, f"seed{args.base_seed}_tmp_cal_data_rank{rank}.json"
    )
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(pipeline.transformer.calibration_data, f)
    logging.info(
        f"[rank={rank}] saved {len(pipeline.transformer.calibration_data)} rows to {tmp_file}"
    )


# =========================================================================
# Main: launch workers, merge per-rank JSONs into one CSV.
# =========================================================================
def main(args):
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.prompt_file, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # Keep dicts as-is so the worker can read both `prompt` and `category` from
    # HPSv3-style entries; fall back to strings for legacy plain-list calib files.
    prompts_list = [item if isinstance(item, dict) else str(item) for item in raw]
    if args.max_prompts > 0:
        prompts_list = prompts_list[: args.max_prompts]
    logging.info(f"loaded {len(prompts_list)} prompts from {args.prompt_file}")

    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise RuntimeError("no CUDA devices visible")
    world_size = min(world_size, len(prompts_list))
    logging.info(f"launching {world_size} worker(s)")

    if world_size == 1:
        # Single-GPU: avoid mp.spawn overhead, but go through the same code path.
        worker(0, 1, args, prompts_list)
    else:
        mp.spawn(worker, args=(world_size, args, prompts_list), nprocs=world_size, join=True)

    # Merge per-rank JSONs into one CSV (sorted by prompt_idx, step).
    all_data = []
    tmp_files = sorted(
        glob.glob(os.path.join(args.output_dir, f"seed{args.base_seed}_tmp_cal_data_rank*.json"))
    )
    for tmp in tmp_files:
        with open(tmp, "r", encoding="utf-8") as f:
            all_data.extend(json.load(f))
        os.remove(tmp)
    all_data.sort(key=lambda d: (d["prompt_idx"], d["step"]))

    csv_path = os.path.join(
        args.output_dir, f"{args.task}_seed{args.base_seed}_cp_calibration_results.csv"
    )
    fieldnames = [
        "prompt_idx",
        "step",
        "delta_y",
        "delta_residual",
        "cp_score",
        "category",
        "prompt",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_data)
    logging.info(f"wrote {len(all_data)} rows to {csv_path}")

    # Quick summary: per-step mean cp_score (good alignment <-> middle ~ 0).
    if all_data:
        scores_by_step: Dict[int, list] = {}
        for d in all_data:
            scores_by_step.setdefault(int(d["step"]), []).append(float(d["cp_score"]))
        logging.info(
            "[summary] per-step mean cp_score (alignment check; middle steps should be ~0):"
        )
        for s in sorted(scores_by_step.keys()):
            arr = np.array(scores_by_step[s])
            logging.info(
                f"  step={s:2d} n={len(arr)} mean={arr.mean():+.5f} "
                f"max={arr.max():+.5f} min={arr.min():+.5f}"
            )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="CP calibration collector for DiCache on FLUX (single-stream, mp.spawn)"
    )
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument(
        "--task",
        type=str,
        default="flux-dev",
        help="tag for output filenames; matches WAN convention",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        required=True,
        help="local path or HF id of FLUX.1-dev / FLUX.1-schnell",
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"]
    )
    parser.add_argument(
        "--num_inference_steps", type=int, default=30, help="FLUX default 30"
    )
    parser.add_argument(
        "--guidance_scale", type=float, default=3.5, help="FLUX dev default 3.5"
    )
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument(
        "--base_seed",
        type=int,
        default=42,
        help="-1 = random per prompt; >=0 = base_seed + prompt_idx per prompt (CP exchangeability)",
    )
    parser.add_argument(
        "--probe_depth", type=int, default=1, help="DiCache default: 1 (1..probe_depth-1 of double blocks)"
    )
    parser.add_argument("--max_prompts", type=int, default=0, help="0 = all")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=512,
        help="T5 token cap; HPSv3 captions can reach ~360 tokens (default 256 truncates)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    args = _parse_args()
    main(args)
