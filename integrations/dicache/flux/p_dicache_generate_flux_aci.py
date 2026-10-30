"""Parallel DiCache + stepwise ACI (Adaptive Conformal Inference) for FLUX.

FLUX-side analog of code/DiCache_CP/DiCacheWAN2.1/p_dicache_generate_stepwise_aci.py
but for a single-stream model. The WAN ACI script multiplexes a `parity = cnt % 2`
buffer (cond/uncond), fires ACI updates on the cond branch only, and emits
"Step k-Cond"/"Step k-Uncond" tags. FLUX is single-stream (CFG folded into a
`guidance` scalar), so we drop the parity bookkeeping entirely:

  - cnt walks 0..num_inference_steps-1 with step +1
  - previous_probe_states / previous_residual / residual_window are SINGLE
    values, not [None, None] / [[], []] lists
  - ACI fires on every real-compute step past the warmup window
  - Skipped_Details rows look like "Step 5, Step 8, Step 12, ..." with no
    Cond / Uncond suffix

ACI behaviour (following the WAN ACI implementation):
  - Calibration produces a MASTER q_hat JSON keyed by (1-alpha): "0.50".."0.95"
  - Inference starts at `current_quantile_level = 0.80` (conservative).
  - On every real-compute step past warmup, we measure the true per-step
    drift of the cached residual and compare it to the user's tolerance
    `rel_l1_thresh` (= the DiCache accumulator threshold = the ACI reality
    budget):
        actual_rel_diff > rel_l1_thresh  ->  level += 0.05 (defensive)
        actual_rel_diff <= rel_l1_thresh ->  level -= 0.05 (aggressive)
    Bounds [0.50, 0.95]; step 0.05 (matches the master JSON's key grid).
  - Each subsequent skip-decision looks up cp_q_hat_dict[f"{level:.2f}"]
    and indexes current_q_list[cnt].

Parallelism: torchrun (RANK / WORLD_SIZE / LOCAL_RANK env vars), DP-only --
each rank holds a full FLUX, processes prompts whose index is rank mod
world_size. No FSDP / Ulysses (FLUX 12B fits one H200).
"""

import argparse
import csv
import gc
import json
import logging
import os
import random
import re
import sys
import warnings
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist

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


# HPSv3 12-category authoritative order (matches hps_split.py and HPDv3 paper).
HPSV3_CATEGORIES = [
    "Animals",
    "Architecture",
    "Arts",
    "Characters",
    "Design",
    "Food",
    "Natural Scenery",
    "Others",
    "Plants",
    "Products",
    "Science",
    "Transportation",
]


def _category_slug(category: str) -> str:
    """Filesystem-safe form: 'Natural Scenery' -> 'Natural_Scenery'."""
    return category.replace(" ", "_")


# =========================================================================
# DiCache forward + stepwise ACI (FLUX, single-stream).
#
# Correspondence map (this file <-> code/DiCache_CP/DiCacheWAN2.1/
# p_dicache_generate_stepwise_aci.py):
#
#   WAN ACI                                   this file (FLUX)
#   ---------------------------------------   ------------------------------
#   parity = cnt % 2                          (none -- single-stream)
#   previous_internal_states[parity]          previous_probe_states (scalar)
#   previous_residual[parity]                 previous_residual    (scalar)
#   residual_cache[parity]                    previous_residual    (same)
#   residual_window[parity], probe_*[parity]  residual_window, probe_residual_window
#   accumulated_rel_l1_distance[parity]       accumulated_rel_l1_distance
#   ACI trigger: parity==0 real compute       ACI trigger: every real compute
#                                              past the warmup window
#   Skipped tag: Step k-Cond / Step k-Uncond  Skipped tag: Step k
#   Total_Passes = sample_steps * 2           Total_Passes = num_inference_steps
# =========================================================================
def dicache_forward_aci(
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
    # Step 1: look up q_hat_all for the CURRENT quantile level (ACI state).
    # ------------------------------------------------------------------
    q_level_str = f"{self.current_quantile_level:.2f}"
    current_q_list = self.cp_q_hat_dict.get(
        q_level_str, self.cp_q_hat_dict.get("0.80")  # fallback if float drift
    )

    # ------------------------------------------------------------------
    # Step 2: probe + skip decision (with CP margin q_t).
    # ------------------------------------------------------------------
    test_hidden_states = None
    test_encoder_hidden_states = None
    warmup_end = int(self.num_steps * self.ret_ratio)
    if self.cnt <= warmup_end or self.cnt == self.num_steps - 1:
        should_calc = True
        self.resume_flag = False
        self.accumulated_rel_l1_distance = 0
    else:
        test_hidden_states = hidden_states.clone()
        test_encoder_hidden_states = encoder_hidden_states.clone()
        probe_blocks = self.transformer_blocks[0 : self.probe_depth]
        for probe_block in probe_blocks:
            test_encoder_hidden_states, test_hidden_states = probe_block(
                hidden_states=test_hidden_states,
                encoder_hidden_states=test_encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )

        delta_x = (
            (hidden_states - self.previous_input).abs().mean()
            / self.previous_input.abs().mean()
        )
        delta_y = (
            (test_hidden_states - self.previous_probe_states).abs().mean()
            / self.previous_probe_states.abs().mean()
        )

        if self.error_choice == "delta_minus":
            error = (delta_y - delta_x).abs()
        else:
            error = delta_y

        # Per-step CP margin at the current ACI level.
        q_t = current_q_list[min(self.cnt, len(current_q_list) - 1)]
        self.accumulated_rel_l1_distance += error + q_t

        if self.accumulated_rel_l1_distance < self.rel_l1_thresh:
            should_calc = False
            self.resume_flag = False
        else:
            should_calc = True
            self.resume_flag = True
            self.accumulated_rel_l1_distance = 0

    # --------- skip path (cache hit) ----------
    if not should_calc:
        ori_hidden_states = hidden_states.clone()
        if len(self.residual_window) >= 2:
            current_residual_indicator = test_hidden_states - hidden_states
            denom = (self.probe_residual_window[-1] - self.probe_residual_window[-2]).abs().mean()
            if denom.item() > 0:
                gamma = (
                    (current_residual_indicator - self.probe_residual_window[-2]).abs().mean()
                    / denom
                ).clip(1, 1.5)
            else:
                gamma = torch.tensor(1.0, device=hidden_states.device)
            hidden_states = hidden_states + (
                self.residual_window[-2]
                + gamma * (self.residual_window[-1] - self.residual_window[-2])
            )
        else:
            hidden_states = hidden_states + self.previous_residual

        self.previous_probe_states = test_hidden_states
        self.previous_input = ori_hidden_states

        if hasattr(self, "skipped_steps_info"):
            self.skipped_steps_info.append(f"Step {self.cnt}")
    # --------- real compute ----------
    else:
        ori_hidden_states = hidden_states.clone()
        if self.resume_flag:
            hidden_states = test_hidden_states
            encoder_hidden_states = test_encoder_hidden_states
            unpass_transformer_blocks = self.transformer_blocks[self.probe_depth :]
        else:
            unpass_transformer_blocks = self.transformer_blocks

        for index_block, block in enumerate(unpass_transformer_blocks):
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
                    hidden_states = (
                        hidden_states + controlnet_block_samples[index_block % len(controlnet_block_samples)]
                    )
                else:
                    hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

            if index_block == self.probe_depth - 1:
                if self.cnt <= warmup_end or self.cnt == self.num_steps - 1:
                    self.previous_probe_states = hidden_states
                else:
                    self.previous_probe_states = test_hidden_states

        # diffusers 0.36 FLUX: single blocks take encoder_hidden_states
        # separately and return (encoder_hidden_states, hidden_states).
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

        residual_x = hidden_states - ori_hidden_states  # the cached quantity

        # --------------------------------------------------------------
        # [ACI online update] -- fires only on real compute past warmup.
        # Uses self.previous_residual = residual from the PRIOR real
        # compute (before we overwrite it below). Single-stream so no
        # parity gating; fires every real compute past warmup.
        # --------------------------------------------------------------
        if self.cnt > warmup_end and self.previous_residual is not None:
            denom = self.previous_residual.abs().mean().item()
            if denom > 0:
                num = (residual_x - self.previous_residual).abs().mean().item()
                actual_rel_diff = num / denom
                if actual_rel_diff > self.rel_l1_thresh:
                    new_level = min(self.aci_max, self.current_quantile_level + self.aci_step)
                else:
                    new_level = max(self.aci_min, self.current_quantile_level - self.aci_step)
                self.current_quantile_level = round(new_level, 2)

        # Update DiCache state AFTER ACI comparison (order matters -- ACI
        # needs the OLD previous_residual).
        self.previous_residual = residual_x
        self.previous_probe_residual = self.previous_probe_states - ori_hidden_states
        self.previous_input = ori_hidden_states
        self.previous_output = hidden_states

        if len(self.residual_window) <= 2:
            self.residual_window.append(residual_x)
            self.probe_residual_window.append(self.previous_probe_residual)
        else:
            self.residual_window[-2] = self.residual_window[-1]
            self.residual_window[-1] = residual_x
            self.probe_residual_window[-2] = self.probe_residual_window[-1]
            self.probe_residual_window[-1] = self.previous_probe_residual

    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)

    self.cnt += 1
    if self.cnt >= self.num_steps:
        # End-of-image cleanup. We DO NOT reset current_quantile_level here
        # -- it's reset per-image in the outer driver (matches WAN ACI).
        self.cnt = 0
        self.accumulated_rel_l1_distance = 0
        self.residual_window = []
        self.probe_residual_window = []

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def sanitize_filename(prompt):
    sanitized = re.sub(r"[^\w\s-]", "", prompt)
    sanitized = sanitized.strip().replace(" ", "_")
    return sanitized[:60]


def _validate_args(args):
    assert args.ckpt_dir is not None
    assert args.q_hat_json is not None and os.path.exists(args.q_hat_json), (
        "ACI mode requires --q_hat_json (a master JSON with multiple alpha keys)"
    )
    if args.hps_mode is None:
        assert args.prompt_json is not None and os.path.exists(args.prompt_json), (
            "prompt_json missing (or pass --hps_mode to drive prompts from hps_splits)"
        )
    else:
        assert os.path.isdir(args.hps_split_dir), f"hps_split_dir not a dir: {args.hps_split_dir}"
        if args.hps_mode != "all":
            assert args.hps_mode in HPSV3_CATEGORIES, (
                f"--hps_mode must be 'all' or one of {HPSV3_CATEGORIES}, got {args.hps_mode!r}"
            )
        if args.num_iterations != 1:
            logging.warning(
                "--num_iterations > 1 with --hps_mode would collide on filenames; forcing 1"
            )
            args.num_iterations = 1
    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(0, 2**31 - 1)
    os.makedirs(args.output_dir, exist_ok=True)


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Parallel DiCache + stepwise ACI for FLUX (single-stream)"
    )
    parser.add_argument("--task", type=str, default="flux-dev")
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])

    parser.add_argument(
        "--prompt_json",
        type=str,
        default=None,
        help="legacy prompt list; ignored if --hps_mode is set",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_iterations", type=int, default=1)

    # HPSv3 split-driven generation.
    parser.add_argument(
        "--hps_mode",
        type=str,
        default=None,
        help="None | 'all' | one of HPSv3 categories. When set, prompts come from "
        "hps_split_dir/hps_test_<Category>.json and outputs go to "
        "<output_dir>/<Category>/<Category>_NNN.jpg with matching .txt sidecar.",
    )
    parser.add_argument(
        "--hps_split_dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hps_splits"),
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=512,
        help="T5 token cap; HPSv3 captions can reach ~360 tokens",
    )

    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--base_seed", type=int, default=-1)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)

    parser.add_argument(
        "--rel_l1_thresh",
        type=float,
        default=0.4,
        help="DiCache accumulator threshold AND ACI reality budget; FLUX delta_y default 0.4",
    )
    parser.add_argument("--ret_ratio", type=float, default=0.2)
    parser.add_argument("--probe_depth", type=int, default=1)
    parser.add_argument(
        "--error_choice", type=str, default="delta_y", choices=["delta_y", "delta_minus"]
    )

    # ACI knobs.
    parser.add_argument(
        "--q_hat_json",
        type=str,
        required=True,
        help="MASTER stepwise_q_hat JSON with keys '0.50'..'0.95'",
    )
    parser.add_argument("--aci_init_quantile_level", type=float, default=0.80)
    parser.add_argument("--aci_step", type=float, default=0.05)
    parser.add_argument("--aci_min", type=float, default=0.50)
    parser.add_argument("--aci_max", type=float, default=0.95)

    args = parser.parse_args()
    _validate_args(args)
    return args


def _init_logging(rank):
    logging.basicConfig(
        level=logging.INFO,
        format=f"[Rank {rank}] [%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(stream=sys.stdout)],
        force=True,
    )


def setup_dicache_aci(pipeline, args):
    """Mount ACI-aware DiCache forward + state on the transformer class."""
    cls = pipeline.transformer.__class__

    cls.forward = dicache_forward_aci
    cls.cnt = 0
    cls.num_steps = args.num_inference_steps
    cls.probe_depth = args.probe_depth
    cls.rel_l1_thresh = args.rel_l1_thresh
    cls.ret_ratio = args.ret_ratio
    cls.error_choice = args.error_choice

    cls.accumulated_rel_l1_distance = 0
    cls.previous_input = None
    cls.previous_output = None
    cls.previous_probe_states = None
    cls.previous_residual = None
    cls.previous_probe_residual = None
    cls.residual_window = []
    cls.probe_residual_window = []
    cls.resume_flag = False
    cls.skipped_steps_info = []

    with open(args.q_hat_json, "r", encoding="utf-8") as f:
        cls.cp_q_hat_dict = json.load(f)
    if f"{args.aci_init_quantile_level:.2f}" not in cls.cp_q_hat_dict:
        raise SystemExit(
            f"init level {args.aci_init_quantile_level:.2f} not a key in q_hat master; "
            f"available: {list(cls.cp_q_hat_dict.keys())}"
        )

    cls.current_quantile_level = round(args.aci_init_quantile_level, 2)
    cls.aci_step = args.aci_step
    cls.aci_min = args.aci_min
    cls.aci_max = args.aci_max

    logging.info(
        f"ACI enabled: init_level={cls.current_quantile_level:.2f} "
        f"step={cls.aci_step} range=[{cls.aci_min:.2f}, {cls.aci_max:.2f}] "
        f"available_keys={list(cls.cp_q_hat_dict.keys())}"
    )


def reset_per_image_state(pipeline, args):
    """Reset transformer cache + ACI state between prompts/iterations."""
    t = pipeline.transformer
    t.cnt = 0
    t.accumulated_rel_l1_distance = 0
    t.previous_input = None
    t.previous_output = None
    t.previous_probe_states = None
    t.previous_residual = None
    t.previous_probe_residual = None
    t.residual_window = []
    t.probe_residual_window = []
    t.resume_flag = False
    t.skipped_steps_info = []
    # Reset ACI level to the initial conservative value for each new image
    # (matches WAN ACI's per-video reset in the outer driver).
    t.current_quantile_level = round(args.aci_init_quantile_level, 2)


def generate(args):
    global_rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank
    _init_logging(global_rank)

    logging.info(
        f"init: global_rank={global_rank} local_rank={local_rank} world_size={world_size}"
    )
    torch.cuda.set_device(local_rank)

    if world_size > 1 and not dist.is_initialized():
        try:
            dist.init_process_group(backend="nccl", init_method="env://")
        except Exception as exc:
            logging.warning(f"dist.init_process_group failed ({exc}); proceeding standalone")

    if dist.is_initialized():
        base_seed = [args.base_seed] if global_rank == 0 else [None]
        dist.broadcast_object_list(base_seed, src=0)
        args.base_seed = base_seed[0]

    # Build job list (HPSv3 split-driven or legacy).
    job_list = []
    if args.hps_mode is not None:
        cats = HPSV3_CATEGORIES if args.hps_mode == "all" else [args.hps_mode]
        for cat in cats:
            slug = _category_slug(cat)
            split_path = os.path.join(args.hps_split_dir, f"hps_test_{slug}.json")
            if not os.path.exists(split_path):
                raise SystemExit(f"missing split file: {split_path}")
            with open(split_path, "r", encoding="utf-8") as f:
                entries = json.load(f)
            cat_dir = os.path.join(args.output_dir, slug)
            os.makedirs(cat_dir, exist_ok=True)
            max_idx = max(e["split_idx"] for e in entries) if entries else 1
            pad = max(3, len(str(max_idx)))
            for e in entries:
                fname = f"{slug}_{e['split_idx']:0{pad}d}.jpg"
                job_list.append(
                    {
                        "prompt": e["prompt"],
                        "save_path": os.path.join(cat_dir, fname),
                        "txt_path": os.path.join(cat_dir, fname[:-4] + ".txt"),
                        "save_filename": fname,
                        "seed_key": len(job_list),
                    }
                )
        logging.info(f"hps_mode={args.hps_mode}: {len(job_list)} jobs across {len(cats)} category(ies)")
    else:
        with open(args.prompt_json, "r", encoding="utf-8") as f:
            json_data = json.load(f)
        for prompt_idx in range(len(json_data)):
            item = json_data[prompt_idx]
            if isinstance(item, dict):
                p = item.get("prompt_en", item.get("prompt", args.prompt))
            else:
                p = str(item)
            for iter_idx in range(args.num_iterations):
                fname = f"{sanitize_filename(p)}-{iter_idx}.png"
                job_list.append(
                    {
                        "prompt": p,
                        "save_path": os.path.join(args.output_dir, fname),
                        "txt_path": None,
                        "save_filename": fname,
                        "seed_key": prompt_idx,
                    }
                )
        logging.info(f"legacy mode: {len(json_data)} prompts x {args.num_iterations} iters = {len(job_list)} jobs")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    pipeline = FluxPipeline.from_pretrained(args.ckpt_dir, torch_dtype=dtype)
    pipeline.to(f"cuda:{device}")
    setup_dicache_aci(pipeline, args)

    total_jobs = len(job_list)
    for job_idx in range(total_jobs):
        if job_idx % world_size != global_rank:
            continue

        job = job_list[job_idx]
        current_prompt = job["prompt"]
        save_path = job["save_path"]
        save_filename = job["save_filename"]
        txt_path = job["txt_path"]

        if os.path.exists(save_path):
            logging.info(f"skip (exists): {save_filename}")
            continue

        logging.info(
            f"gen [{job_idx + 1}/{total_jobs}]: {current_prompt[:60]}..."
        )

        reset_per_image_state(pipeline, args)

        seed = args.base_seed + job["seed_key"]
        generator = torch.Generator(device="cpu").manual_seed(seed)

        try:
            img = pipeline(
                current_prompt,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                height=args.height,
                width=args.width,
                max_sequence_length=args.max_sequence_length,
                generator=generator,
                output_type="pil",
            ).images[0]

            skipped = pipeline.transformer.skipped_steps_info
            total_passes = args.num_inference_steps  # single-stream: NOT x2
            skip_rate = (len(skipped) / total_passes) * 100 if total_passes else 0.0
            final_level = pipeline.transformer.current_quantile_level
            logging.info(
                f"skip: {len(skipped)}/{total_passes} ({skip_rate:.1f}%) "
                f"final_quantile={final_level:.2f}"
            )

            csv_path = os.path.join(
                args.output_dir, f"dicache_aci_skip_stats_rank_{global_rank}.csv"
            )
            file_exists = os.path.exists(csv_path)
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if not file_exists:
                    w.writerow(
                        [
                            "Prompt",
                            "Filename",
                            "Total_Passes",
                            "Skipped",
                            "Skip_Rate",
                            "Final_Quantile_Level",
                            "Skipped_Details",
                        ]
                    )
                w.writerow(
                    [
                        current_prompt,
                        save_filename,
                        total_passes,
                        len(skipped),
                        f"{skip_rate:.2f}%",
                        f"{final_level:.2f}",
                        ", ".join(skipped),
                    ]
                )

            if save_path.lower().endswith(".jpg"):
                img.convert("RGB").save(save_path, format="JPEG", quality=95)
            else:
                img.save(save_path)
            if txt_path is not None:
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(current_prompt)
            logging.info(f"saved: {save_path}")
        except Exception as exc:
            logging.exception(f"error on job {job_idx}: {exc}")

    if dist.is_initialized():
        dist.barrier()
    logging.info(f"rank {global_rank} done")


if __name__ == "__main__":
    args = _parse_args()
    generate(args)
