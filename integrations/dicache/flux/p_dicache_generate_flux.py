"""Parallel batch generation with DiCache (+ optional STATIC CP margin) for FLUX.

Vanilla-baseline parallel inference for the FLUX + DiCache stack. This is the
"no ACI" counterpart to p_dicache_generate_flux_aci.py and the FLUX-side
analog of code/DiCache_CP/DiCacheWAN2.1/p_dicache_generate.py.

Why a vanilla parallel version exists:
  1. Iso-speed quality comparisons in the paper need a batch baseline. The
     upstream demo code/DiCache/FLUX/run_flux_dicache.py has a hard-coded
     prompt and seed and no parallelism -- not usable for batch eval.
  2. Smoke-debugging: if CP/ACI runs go wrong, you can A/B against this
     script with the same args (drop --q_hat_json) to isolate "is vanilla
     itself broken" vs. "is my CP/ACI patch broken".

Parallelism: torchrun. Each rank reads RANK/WORLD_SIZE/LOCAL_RANK from env,
binds one GPU, processes jobs whose index is its rank modulo world_size.

Single-stream model: FLUX folds CFG into a `guidance` scalar in the time
embedding, so each diffusion step calls the transformer ONCE. `cnt` walks
0..num_inference_steps-1 with step +1 (NOT x2 as in WAN).  `Total_Passes`
in the CSV equals num_inference_steps.

Optional static CP margin:
  --q_hat_json stepwise_q_hat_master_seed*.json
  --cp_alpha_key 0.90
inflates the accumulator by q_hat[cnt] per step (safety margin from
calibration). Omit --q_hat_json for plain DiCache (q_t = 0).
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
# DiCache forward with OPTIONAL static CP margin.
#
# Structurally identical to code/DiCache/FLUX/run_flux_dicache.py's
# `dicache_forward`; the only difference is
#     accumulated_rel_l1_distance += error + q_t
# where q_t = q_hat_all[cnt] if q_hat_all is loaded, else 0.0.
# =========================================================================
def dicache_forward(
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

    # ------------------ Online Probe Profiling Scheme --------------------
    test_hidden_states = None
    test_encoder_hidden_states = None
    if self.cnt <= int(self.ret_ratio * self.num_steps) or self.cnt == self.num_steps - 1:
        # Warmup window or last step: always compute, no probe needed.
        should_calc = True
        self.resume_flag = False
        self.accumulated_rel_l1_distance = 0
    else:
        # Probe + skip decision (matches run_flux_dicache.py).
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
        else:  # delta_y
            error = delta_y

        # Static CP margin: q_t = q_hat[cnt] if loaded, else 0.
        q_t = self.q_hat_all[self.cnt] if self.q_hat_all is not None else 0.0
        self.accumulated_rel_l1_distance += error + q_t

        if self.accumulated_rel_l1_distance < self.rel_l1_thresh:
            should_calc = False
            self.resume_flag = False
        else:
            should_calc = True
            self.resume_flag = True
            self.accumulated_rel_l1_distance = 0

    # --------- skip path (cache hit) or full compute ----------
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
                if self.cnt <= int(self.ret_ratio * self.num_steps) or self.cnt == self.num_steps - 1:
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

        self.previous_residual = hidden_states - ori_hidden_states
        self.previous_probe_residual = self.previous_probe_states - ori_hidden_states
        self.previous_input = ori_hidden_states
        self.previous_output = hidden_states

        # Bounded windows of size 2 (mirrors WAN ACI hygiene).
        if len(self.residual_window) <= 2:
            self.residual_window.append(self.previous_residual)
            self.probe_residual_window.append(self.previous_probe_residual)
        else:
            self.residual_window[-2] = self.residual_window[-1]
            self.residual_window[-1] = self.previous_residual
            self.probe_residual_window[-2] = self.probe_residual_window[-1]
            self.probe_residual_window[-1] = self.previous_probe_residual

    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)

    self.cnt += 1
    if self.cnt >= self.num_steps:
        # End-of-image cleanup; outer loop also resets per-image.
        self.cnt = 0
        self.accumulated_rel_l1_distance = 0
        self.residual_window = []
        self.probe_residual_window = []

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)

    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


# =========================================================================
# Filename sanitizer following the WAN output convention.
# =========================================================================
def sanitize_filename(prompt):
    sanitized = re.sub(r"[^\w\s-]", "", prompt)
    sanitized = sanitized.strip().replace(" ", "_")
    return sanitized[:60]


# =========================================================================
# Setup helpers.
# =========================================================================
def _validate_args(args):
    assert args.ckpt_dir is not None
    if args.hps_mode is None:
        # Legacy path: must provide prompt_json explicitly.
        assert args.prompt_json is not None and os.path.exists(args.prompt_json), (
            "prompt_json missing (or pass --hps_mode to drive prompts from hps_splits)"
        )
    else:
        # HPSv3 mode: prompt_json is ignored, prompts come from hps_split_dir.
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
        description="Parallel DiCache (+ optional static CP margin) for FLUX (single-stream)"
    )
    parser.add_argument(
        "--task", type=str, default="flux-dev", help="tag for output filenames; matches WAN convention"
    )
    parser.add_argument("--ckpt_dir", type=str, required=True)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])

    # Batch I/O.
    parser.add_argument(
        "--prompt_json",
        type=str,
        default=None,
        help="legacy prompt list (list[str] or list[dict with prompt/prompt_en]); "
        "ignored if --hps_mode is set",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="output dir for images + per-rank skip-stats CSVs",
    )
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
        "--disable_cache",
        action="store_true",
        help="run the full transformer every step (no probe, no skip). Use this "
        "for the LPIPS/SSIM/PSNR reference baseline.",
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=512,
        help="T5 token cap; HPSv3 captions can reach ~360 tokens (default 256 truncates)",
    )

    # Sampling.
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--base_seed", type=int, default=-1)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)

    # DiCache knobs.
    parser.add_argument(
        "--rel_l1_thresh",
        type=float,
        default=0.4,
        help="DiCache accumulator threshold; FLUX delta_y default 0.4, delta_minus default 0.08",
    )
    parser.add_argument(
        "--ret_ratio",
        type=float,
        default=0.2,
        help="first ret_ratio * num_steps are warmup (always compute)",
    )
    parser.add_argument("--probe_depth", type=int, default=1)
    parser.add_argument(
        "--error_choice", type=str, default="delta_y", choices=["delta_y", "delta_minus"]
    )

    # Static CP margin (optional).
    parser.add_argument(
        "--q_hat_json",
        type=str,
        default=None,
        help="stepwise_q_hat_master_seed*.json; omit for vanilla DiCache",
    )
    parser.add_argument("--cp_alpha_key", type=str, default="0.90")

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


def setup_dicache(pipeline, args):
    """Mount DiCache forward + state + optional static q_hat on the DiT class.

    With --disable_cache we leave the stock FluxTransformer2DModel.forward in
    place (no probe, no skip) and only attach an empty `skipped_steps_info`
    so the CSV-writing branch in generate() can run uniformly across settings.
    """
    cls = pipeline.transformer.__class__

    if args.disable_cache:
        cls.skipped_steps_info = []
        cls.q_hat_all = None
        logging.info("--disable_cache: stock forward, no probe, no skip (LPIPS reference)")
        return

    cls.forward = dicache_forward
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

    # Optional static CP margin (one alpha key from the master JSON).
    if args.q_hat_json is not None:
        with open(args.q_hat_json, "r", encoding="utf-8") as f:
            master = json.load(f)
        if args.cp_alpha_key not in master:
            raise SystemExit(
                f"key '{args.cp_alpha_key}' not in {args.q_hat_json} "
                f"(have {list(master.keys())})"
            )
        cls.q_hat_all = master[args.cp_alpha_key]
        if len(cls.q_hat_all) != args.num_inference_steps:
            logging.warning(
                f"q_hat length {len(cls.q_hat_all)} != num_inference_steps {args.num_inference_steps}; "
                "indexing will saturate at last entry"
            )
        logging.info(
            f"loaded q_hat[{args.cp_alpha_key}]: len={len(cls.q_hat_all)} "
            f"max={max(cls.q_hat_all):.5f} mean={sum(cls.q_hat_all)/len(cls.q_hat_all):.5f}"
        )
    else:
        cls.q_hat_all = None
        logging.info("no --q_hat_json: running vanilla DiCache (q_t = 0)")


def reset_per_image_state(pipeline, args):
    """Reset transformer cache state between prompts/iterations."""
    t = pipeline.transformer
    t.skipped_steps_info = []
    if args.disable_cache:
        return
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

    # Lightweight init only when running under torchrun (world_size > 1) so
    # rank 0 can broadcast a synced base_seed. Single-process runs skip this.
    if world_size > 1 and not dist.is_initialized():
        try:
            dist.init_process_group(backend="nccl", init_method="env://")
        except Exception as exc:
            logging.warning(f"dist.init_process_group failed ({exc}); proceeding standalone")

    if dist.is_initialized():
        base_seed = [args.base_seed] if global_rank == 0 else [None]
        dist.broadcast_object_list(base_seed, src=0)
        args.base_seed = base_seed[0]

    # Build job list: HPSv3 split-driven (--hps_mode) or legacy (--prompt_json).
    job_list = []  # list of dicts: {prompt, save_path, txt_path, save_filename, prompt_idx}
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
            # filename pad width adapts to max split_idx in this category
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
                        # seed offset key, stable across categories: hash by global slot order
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
                        "txt_path": None,  # legacy mode: no sidecar
                        "save_filename": fname,
                        "seed_key": prompt_idx,
                    }
                )
        logging.info(f"legacy mode: {len(json_data)} prompts x {args.num_iterations} iters = {len(job_list)} jobs")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    pipeline = FluxPipeline.from_pretrained(args.ckpt_dir, torch_dtype=dtype)
    pipeline.to(f"cuda:{device}")
    setup_dicache(pipeline, args)

    total_jobs = len(job_list)
    for job_idx in range(total_jobs):
        # Stride sharding across ranks (DP).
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

            skipped = getattr(pipeline.transformer, "skipped_steps_info", [])
            total_passes = args.num_inference_steps  # single-stream: NOT x2
            skip_rate = (len(skipped) / total_passes) * 100 if total_passes else 0.0
            logging.info(
                f"skip stats: {len(skipped)}/{total_passes} ({skip_rate:.1f}%) "
                f"{current_prompt[:30]}..."
            )

            csv_path = os.path.join(
                args.output_dir, f"dicache_skip_stats_rank_{global_rank}.csv"
            )
            file_exists = os.path.exists(csv_path)
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if not file_exists:
                    w.writerow(
                        ["Prompt", "Filename", "Total_Passes", "Skipped", "Skip_Rate", "Skipped_Details"]
                    )
                w.writerow(
                    [
                        current_prompt,
                        save_filename,
                        total_passes,
                        len(skipped),
                        f"{skip_rate:.2f}%",
                        ", ".join(skipped),
                    ]
                )

            # Write image. JPG when filename ends with .jpg (HPSv3 mode), else PNG.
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
