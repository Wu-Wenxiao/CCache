# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Parallel version of DiCache Calibration (Joint-Stream Dual Forward)
# Each GPU independently handles a disjoint subset of prompts to collect ACI calibration data.

import argparse
from datetime import datetime
import logging
import os
import sys
import warnings
import json
import csv
import glob

warnings.filterwarnings('ignore')

import torch
import torch.multiprocessing as mp
import random
from contextlib import contextmanager
import torch.cuda.amp as amp
import numpy as np
import math
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as TF

import wan
from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, MAX_AREA_CONFIGS
from wan.utils.utils import cache_video, str2bool
from wan.modules.model import sinusoidal_embedding_1d
from wan.utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                               get_sampling_sigmas, retrieve_timesteps)
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

EXAMPLE_PROMPT = {
    "t2v-1.3B": {"prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."},
    "t2v-14B":  {"prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."},
    "t2i-14B":  {"prompt": "一个朴素端庄的美人"},
    "i2v-14B":  {"prompt": "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard.",
                 "image":  "examples/i2v_input.JPG"},
}

# ===========================================================
# 生成函数 (Joint 结构，同时传入 cond 和 uncond)
# ===========================================================
def t2v_generate(
    self, input_prompt,
    size=(1280, 720), frame_num=81, shift=5.0,
    sample_solver='unipc', sampling_steps=50,
    guide_scale=5.0, n_prompt="", seed=-1, offload_model=True,
):
    F_num = frame_num
    target_shape = (self.vae.model.z_dim, (F_num - 1) // self.vae_stride[0] + 1, size[1] // self.vae_stride[1], size[0] // self.vae_stride[2])
    seq_len = math.ceil((target_shape[2] * target_shape[3]) / (self.patch_size[1] * self.patch_size[2]) * target_shape[1] / self.sp_size) * self.sp_size

    if n_prompt == "": n_prompt = self.sample_neg_prompt
    seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
    seed_g = torch.Generator(device=self.device)
    seed_g.manual_seed(seed)

    if not self.t5_cpu:
        self.text_encoder.model.to(self.device)
        context = self.text_encoder([input_prompt], self.device)
        context_null = self.text_encoder([n_prompt], self.device)
        if offload_model:
            self.text_encoder.model.cpu()
            torch.cuda.empty_cache() 
    else:
        context = self.text_encoder([input_prompt], torch.device('cpu'))
        context_null = self.text_encoder([n_prompt], torch.device('cpu'))
        context = [t.to(self.device) for t in context]
        context_null = [t.to(self.device) for t in context_null]

    noise = [torch.randn(target_shape[0], target_shape[1], target_shape[2], target_shape[3], dtype=torch.float32, device=self.device, generator=seed_g)]

    @contextmanager
    def noop_no_sync(): yield
    no_sync = getattr(self.model, 'no_sync', noop_no_sync)

    with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():
        if sample_solver == 'unipc':
            sample_scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)
            sample_scheduler.set_timesteps(sampling_steps, device=self.device, shift=shift)
            timesteps = sample_scheduler.timesteps
        elif sample_solver == 'dpm++':
            sample_scheduler = FlowDPMSolverMultistepScheduler(num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps, _ = retrieve_timesteps(sample_scheduler, device=self.device, sigmas=sampling_sigmas)

        latents = noise
        if offload_model: self.model.to(self.device)

        for _, t in enumerate(tqdm(timesteps, desc=f"[GPU{self.device}]", leave=False)):
            latent_model_input = latents
            timestep = torch.stack([t])

            out_c_list, out_u_list = self.model(
                latent_model_input, t=timestep, 
                context_cond=context, context_uncond=context_null, seq_len=seq_len
            )
            noise_pred_cond = out_c_list[0]
            noise_pred_uncond = out_u_list[0]
            noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)

            temp_x0 = sample_scheduler.step(noise_pred.unsqueeze(0), t, latents[0].unsqueeze(0), return_dict=False, generator=seed_g)[0]
            latents = [temp_x0.squeeze(0)]

        x0 = latents
        if offload_model:
            self.model.cpu()
            torch.cuda.empty_cache()
        videos = self.vae.decode(x0)

    del noise, latents, sample_scheduler
    if offload_model:
        import gc
        gc.collect()
        torch.cuda.synchronize()
    return videos[0]

def i2v_generate(self, input_prompt, img, max_area=720 * 1280, frame_num=81, shift=5.0, sample_solver='unipc', sampling_steps=40, guide_scale=5.0, n_prompt="", seed=-1, offload_model=True):
    img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(self.device)
    F_num = frame_num
    h, w = img.shape[1:]
    aspect_ratio = h / w
    lat_h = round(np.sqrt(max_area * aspect_ratio) // self.vae_stride[1] // self.patch_size[1] * self.patch_size[1])
    lat_w = round(np.sqrt(max_area / aspect_ratio) // self.vae_stride[2] // self.patch_size[2] * self.patch_size[2])
    h, w = lat_h * self.vae_stride[1], lat_w * self.vae_stride[2]

    max_seq_len = ((F_num - 1) // self.vae_stride[0] + 1) * lat_h * lat_w // (self.patch_size[1] * self.patch_size[2])
    max_seq_len = int(math.ceil(max_seq_len / self.sp_size)) * self.sp_size

    seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
    seed_g = torch.Generator(device=self.device)
    seed_g.manual_seed(seed)
    noise = torch.randn(self.vae.model.z_dim, (F_num - 1) // self.vae_stride[0] + 1, lat_h, lat_w, dtype=torch.float32, generator=seed_g, device=self.device)

    msk = torch.ones(1, F_num, lat_h, lat_w, device=self.device)
    msk[:, 1:] = 0
    msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
    msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w).transpose(1, 2)[0]

    if n_prompt == "": n_prompt = self.sample_neg_prompt

    if not self.t5_cpu:
        self.text_encoder.model.to(self.device)
        context = self.text_encoder([input_prompt], self.device)
        context_null = self.text_encoder([n_prompt], self.device)
        if offload_model:
            self.text_encoder.model.cpu()
            torch.cuda.empty_cache()
    else:
        context = self.text_encoder([input_prompt], torch.device('cpu'))
        context_null = self.text_encoder([n_prompt], torch.device('cpu'))
        context = [t.to(self.device) for t in context]
        context_null = [t.to(self.device) for t in context_null]

    self.clip.model.to(self.device)
    clip_context = self.clip.visual([img[:, None, :, :]])
    if offload_model: self.clip.model.cpu()

    y = self.vae.encode([torch.concat([torch.nn.functional.interpolate(img[None].cpu(), size=(h, w), mode='bicubic').transpose(0, 1), torch.zeros(3, F_num-1, h, w)], dim=1).to(self.device)])[0]
    y = torch.concat([msk, y])

    @contextmanager
    def noop_no_sync(): yield
    no_sync = getattr(self.model, 'no_sync', noop_no_sync)

    with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():
        if sample_solver == 'unipc':
            sample_scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)
            sample_scheduler.set_timesteps(sampling_steps, device=self.device, shift=shift)
            timesteps = sample_scheduler.timesteps
        elif sample_solver == 'dpm++':
            sample_scheduler = FlowDPMSolverMultistepScheduler(num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps, _ = retrieve_timesteps(sample_scheduler, device=self.device, sigmas=sampling_sigmas)

        latent = noise
        if offload_model: self.model.to(self.device)

        for _, t in enumerate(tqdm(timesteps, desc=f"[GPU{self.device}]", leave=False)):
            latent_model_input = [latent.to(self.device)]
            timestep = torch.stack([t]).to(self.device)

            out_c_list, out_u_list = self.model(
                latent_model_input, t=timestep, 
                context_cond=[context[0]], context_uncond=context_null,
                seq_len=max_seq_len, clip_fea=clip_context, y=[y]
            )
            noise_pred_cond = out_c_list[0].to(torch.device('cpu') if offload_model else self.device)
            if offload_model: torch.cuda.empty_cache()
            
            noise_pred_uncond = out_u_list[0].to(torch.device('cpu') if offload_model else self.device)
            if offload_model: torch.cuda.empty_cache()

            noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)
            latent = latent.to(torch.device('cpu') if offload_model else self.device)

            temp_x0 = sample_scheduler.step(noise_pred.unsqueeze(0), t, latent.unsqueeze(0), return_dict=False, generator=seed_g)[0]
            latent = temp_x0.squeeze(0)

        x0 = [latent.to(self.device)]
        if offload_model:
            self.model.cpu()
            torch.cuda.empty_cache()
        videos = self.vae.decode(x0)

    del noise, latent, sample_scheduler
    if offload_model:
        import gc
        gc.collect()
        torch.cuda.synchronize()
    return videos[0]


# ===========================================================
# DiCache 强制标定前向传播
# ===========================================================
def dicache_joint_forward_calibration(
    self, x, t, context_cond, context_uncond, seq_len, clip_fea=None, y=None,
):
    """强制跑完所有层，并且收集 probe 与 ground truth 之间的差异。"""
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)

    if y is not None: x_cat = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
    else: x_cat = x

    x_emb = [self.patch_embedding(u.unsqueeze(0)) for u in x_cat]
    grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x_emb])
    x_emb = [u.flatten(2).transpose(1, 2) for u in x_emb]
    seq_lens = torch.tensor([u.size(1) for u in x_emb], dtype=torch.long)
    x_emb = torch.cat([torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1) for u in x_emb])

    with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))

    context_cond_emb = self.text_embedding(
        torch.stack([torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context_cond])
    )
    context_uncond_emb = self.text_embedding(
        torch.stack([torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context_uncond])
    )

    if clip_fea is not None:
        context_clip = self.img_emb(clip_fea)
        context_cond_emb = torch.concat([context_clip, context_cond_emb], dim=1)
        context_uncond_emb = torch.concat([context_clip, context_uncond_emb], dim=1)

    kwargs_cond = dict(e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes, freqs=self.freqs, context=context_cond_emb, context_lens=None)
    kwargs_uncond = dict(e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes, freqs=self.freqs, context=context_uncond_emb, context_lens=None)

    x_cond = x_emb.clone()
    x_uncond = x_emb.clone()

    # ================= Probe Phase =================
    test_x_cond = x_cond.clone()
    for block in self.blocks[0:self.probe_depth]:
        test_x_cond = block(test_x_cond, **kwargs_cond)
        
    test_x_uncond = x_uncond.clone()
    for block in self.blocks[0:self.probe_depth]:
        test_x_uncond = block(test_x_uncond, **kwargs_uncond)

    if self.previous_internal_states[0] is not None:
        delta_y_cond = (test_x_cond - self.previous_internal_states[0]).abs().mean() / self.previous_internal_states[0].abs().mean()
    else:
        delta_y_cond = torch.tensor(0.0)

    if self.previous_internal_states[1] is not None:
        delta_y_uncond = (test_x_uncond - self.previous_internal_states[1]).abs().mean() / self.previous_internal_states[1].abs().mean()
    else:
        delta_y_uncond = torch.tensor(0.0)

    # ================= Full Phase (强制全量执行) =================
    curr_x_cond = test_x_cond
    for ind, block in enumerate(self.blocks[self.probe_depth:]):
        curr_x_cond = block(curr_x_cond, **kwargs_cond)
    x_cond_out = curr_x_cond

    curr_x_uncond = test_x_uncond
    for ind, block in enumerate(self.blocks[self.probe_depth:]):
        curr_x_uncond = block(curr_x_uncond, **kwargs_uncond)
    x_uncond_out = curr_x_uncond

    # ================= 记录 ACI 标定数据 =================
    # if self.residual_cache[0] is not None and self.cnt >= int(self.num_steps * self.ret_ratio):
    if self.residual_cache[0] is not None:
        # Cond
        current_residual_cond = x_cond_out - x_cond
        denom_c = self.residual_cache[0].abs().mean().item()
        num_c = (current_residual_cond - self.residual_cache[0]).abs().mean().item()
        gt_diff_cond = num_c / denom_c if denom_c > 0 else 0.0
        
        # DiCache 的残差缺口：实际误差 减去 探路预期误差
        cp_score_c = max(0.0, gt_diff_cond - delta_y_cond.item())

        self.calibration_data.append({
            "prompt_idx": getattr(self, "current_prompt_idx", 0),
            "step":       self.cnt*2,
            "flow_type":  "cond",
            "delta_y":    delta_y_cond.item(),
            "gt_diff":    gt_diff_cond,
            "cp_score":   cp_score_c,
            "prompt":     getattr(self, "current_prompt", ""),
        })

        # Uncond
        current_residual_uncond = x_uncond_out - x_uncond
        denom_u = self.residual_cache[1].abs().mean().item()
        num_u = (current_residual_uncond - self.residual_cache[1]).abs().mean().item()
        gt_diff_uncond = num_u / denom_u if denom_u > 0 else 0.0
        
        cp_score_u = max(0.0, gt_diff_uncond - delta_y_uncond.item())

        self.calibration_data.append({
            "prompt_idx": getattr(self, "current_prompt_idx", 0),
            "step":       self.cnt*2+1,
            "flow_type":  "uncond",
            "delta_y":    delta_y_uncond.item(),
            "gt_diff":    gt_diff_uncond,
            "cp_score":   cp_score_u,
            "prompt":     getattr(self, "current_prompt", ""),
        })

    # ================= State Updates =================
    self.previous_internal_states[0] = test_x_cond
    self.previous_internal_states[1] = test_x_uncond

    self.residual_cache[0] = x_cond_out - x_cond
    self.residual_cache[1] = x_uncond_out - x_uncond
    
    out_c = self.head(x_cond_out, e)
    out_c = self.unpatchify(out_c, grid_sizes)
    
    out_u = self.head(x_uncond_out, e)
    out_u = self.unpatchify(out_u, grid_sizes)
    
    self.cnt += 1
    if self.cnt >= self.num_steps:
        self.cnt = 0
        
    return [u.float() for u in out_c], [u.float() for u in out_u]

# ===========================================================
# 每个 GPU 进程的 worker 函数
# ===========================================================
def worker(rank: int, world_size: int, args, prompts_list: list):
    import gc
    import torch.distributed as dist

    device = rank 
    torch.cuda.set_device(device)

    if rank == 0:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s][rank0] %(levelname)s: %(message)s", handlers=[logging.StreamHandler(sys.stdout)])
    else:
        logging.basicConfig(level=logging.ERROR)

    if world_size > 1 and args.use_nccl:
        dist.init_process_group(backend="nccl", init_method="env://", rank=rank, world_size=world_size)

    local_prompts = [p for i, p in enumerate(prompts_list) if i % world_size == rank]
    local_indices = [i for i in range(len(prompts_list)) if i % world_size == rank]

    logging.info(f"[rank={rank}] Assigned {len(local_prompts)} / {len(prompts_list)} prompts.")

    cfg = WAN_CONFIGS[args.task]
    is_i2v = "i2v" in args.task

    pipeline_kwargs = {
        "config": cfg, "checkpoint_dir": args.ckpt_dir, "device_id": device,
        "rank": rank if (world_size > 1 and args.use_nccl) else 0,
        "t5_fsdp": args.t5_fsdp, "dit_fsdp": args.dit_fsdp, "use_usp": False, "t5_cpu": args.t5_cpu,
    }

    if not is_i2v:
        wan_pipeline = wan.WanT2V(**pipeline_kwargs)
        wan_pipeline.__class__.generate = t2v_generate
    else:
        wan_pipeline = wan.WanI2V(**pipeline_kwargs)
        wan_pipeline.__class__.generate = i2v_generate

    wan_pipeline.model.__class__.forward = dicache_joint_forward_calibration
    wan_pipeline.model.__class__.num_steps = args.sample_steps 
    wan_pipeline.model.__class__.ret_ratio = args.ret_ratio
    wan_pipeline.model.__class__.probe_depth = 1 
    wan_pipeline.model.__class__.calibration_data = [] 

    for local_i, (p_idx, current_prompt) in enumerate(zip(local_indices, local_prompts)):
        logging.info(f"[rank={rank}] [{local_i+1}/{len(local_prompts)}] Global idx={p_idx}: {current_prompt[:60]}")

        # 状态重置
        wan_pipeline.model.current_prompt_idx  = p_idx
        wan_pipeline.model.cnt                 = 0
        wan_pipeline.model.previous_internal_states = [None, None]
        wan_pipeline.model.residual_cache           = [None, None]
        wan_pipeline.model.current_prompt      = current_prompt

        current_seed = args.base_seed if args.base_seed == -1 else args.base_seed + p_idx

        img = None
        if is_i2v:
            img_path = getattr(args, 'image', EXAMPLE_PROMPT["i2v-14B"]["image"])
            img = Image.open(img_path).convert("RGB")
            _ = wan_pipeline.generate(
                current_prompt, img, max_area=MAX_AREA_CONFIGS[args.size], frame_num=args.frame_num,
                shift=args.sample_shift, sample_solver=args.sample_solver, sampling_steps=args.sample_steps,
                guide_scale=args.sample_guide_scale, seed=current_seed, offload_model=args.offload_model
            )
        else:
            _ = wan_pipeline.generate(
                current_prompt, size=SIZE_CONFIGS[args.size], frame_num=args.frame_num,
                shift=args.sample_shift, sample_solver=args.sample_solver, sampling_steps=args.sample_steps,
                guide_scale=args.sample_guide_scale, seed=current_seed, offload_model=args.offload_model
            )

    # 导出临时 JSON 数据进行 IPC 通信
    local_data = wan_pipeline.model.__class__.calibration_data
    tmp_file = f"dicache_seed{args.base_seed}_tmp_cal_data_rank{rank}.json"
    with open(tmp_file, 'w', encoding='utf-8') as f:
        json.dump(local_data, f)
    logging.info(f"[rank={rank}] Done. Saved {len(local_data)} records to {tmp_file}.")

    if world_size > 1 and args.use_nccl and dist.is_initialized():
        dist.destroy_process_group()

# ===========================================================
# 汇总、计算分位数、保存 CSV 及 ACI 字典 JSON
# ===========================================================
def calculate_q_hat(scores_array, alpha):
    n = len(scores_array)
    if n == 0: return 0.0
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores_array, q_level, method='higher')

def aggregate_and_report(all_data: list, args):
    csv_file = f"dicache_{args.task}_seed{args.base_seed}_cp_calibration_results.csv"
    fieldnames = ["prompt_idx", "step", "flow_type", "delta_y", "gt_diff", "cp_score", "prompt"]
    with open(csv_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_data)
    logging.info(f"Saved {len(all_data)} records to {csv_file}")

    scores_cond   = np.array([d['cp_score'] for d in all_data if d.get('flow_type') == 'cond'])
    scores_uncond = np.array([d['cp_score'] for d in all_data if d.get('flow_type') == 'uncond'])

    logging.info("\n" + "="*60)
    logging.info(" DiCache Conformal Prediction Calibration Results")
    logging.info("="*60)

    if len(scores_cond) > 0:
        logging.info(f" [Condition Flow] Total Points: {len(scores_cond)}")
        logging.info(f"   Max Error : {np.max(scores_cond):.6f}")
        logging.info(f"   Mean Error: {np.mean(scores_cond):.6f}")
        logging.info(f"   -> Global q_hat (95% Conf): {calculate_q_hat(scores_cond, 0.05):.6f}")
    if len(scores_uncond) > 0:
        logging.info(f" [Uncondition Flow] Total Points: {len(scores_uncond)}")
        logging.info(f"   Max Error : {np.max(scores_uncond):.6f}")
        logging.info(f"   Mean Error: {np.mean(scores_uncond):.6f}")
        logging.info(f"   -> Global q_hat (95% Conf): {calculate_q_hat(scores_uncond, 0.05):.6f}")
    
    # =========================================================================
    # 生成 0-99 交替 (偶数 Cond, 奇数 Uncond) 的 ACI q_hat 字典 JSON
    # =========================================================================
    q_dict = {}
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.3, 0.35, 0.4, 0.45, 0.50]  # 对应 0.95, 0.90, 0.80, 0.50 置信度档位
    
    for alpha in alphas:
        q_label = f"{(1 - alpha):.2f}"
        q_list = []
        
        for step in range(args.sample_steps):
            # 【修改】：CSV 里的 step 已经变成了 0~99 格式，这里用 step*2 和 step*2+1 去捞数据
            scores_c = [d['cp_score'] for d in all_data if d['step'] == step * 2 and d['flow_type'] == 'cond']
            scores_u = [d['cp_score'] for d in all_data if d['step'] == step * 2 + 1 and d['flow_type'] == 'uncond']
            
            q_hat_c = float(calculate_q_hat(scores_c, alpha)) if scores_c else 0.0
            q_hat_u = float(calculate_q_hat(scores_u, alpha)) if scores_u else 0.0
            
            # 填入第 0 步和第 1 步的缺省值（因为物理上第一步无法做残差比较）
            if step == 0:
                q_list.append(0.0) # Step 0 (Cond, cnt=0)
                q_list.append(0.0) # Step 1 (Uncond, cnt=0)
            else:
                q_list.append(q_hat_c) # 偶数位 Cond
                q_list.append(q_hat_u) # 奇数位 Uncond
            
        q_dict[q_label] = q_list

    json_out = f"dicache_q_hat_seed{args.base_seed}.json"
    with open(json_out, "w") as f:
        json.dump(q_dict, f, indent=4)
    logging.info("-" * 60)
    logging.info(f" Successfully exported 0-99 format ACI q_hat dictionary to: {json_out}")
    logging.info("="*60 + "\n")


# ===========================================================
# 主入口
# ===========================================================
def generate(args):
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s", handlers=[logging.StreamHandler(sys.stdout)])

    prompts_list = []
    if args.prompt_file and os.path.exists(args.prompt_file):
        with open(args.prompt_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in data:
                prompts_list.append(item["prompt_en"] if "prompt_en" in item else item.get("prompt", args.prompt))
    else:
        prompts_list.append(args.prompt if args.prompt else EXAMPLE_PROMPT[args.task]["prompt"])

    logging.info(f"Loaded {len(prompts_list)} prompts.")

    world_size = torch.cuda.device_count()
    if world_size == 0: raise RuntimeError("No CUDA devices found.")
    world_size = min(world_size, len(prompts_list)) 
    logging.info(f"Launching {world_size} parallel GPU workers.")

    mp.spawn(worker, args=(world_size, args, prompts_list), nprocs=world_size, join=True)

    # 合并 IPC 临时文件
    all_data = []
    tmp_files = glob.glob(f"dicache_seed{args.base_seed}_tmp_cal_data_rank*.json")
    for tmp_file in tmp_files:
        with open(tmp_file, 'r', encoding='utf-8') as f:
            all_data.extend(json.load(f))
        os.remove(tmp_file) 

    all_data.sort(key=lambda d: (d['prompt_idx'], d['step']))
    aggregate_and_report(all_data, args)


def _validate_args(args):
    assert args.ckpt_dir is not None, "Please specify the checkpoint directory."
    if args.sample_steps is None: args.sample_steps = 40 if "i2v" in args.task else 50
    if args.sample_shift is None: args.sample_shift = 3.0 if "i2v" in args.task and args.size in ["832*480", "480*832"] else 5.0
    if args.frame_num is None: args.frame_num = 1 if "t2i" in args.task else 81
    args.base_seed = args.base_seed if args.base_seed >= 0 else -1

def _parse_args():
    parser = argparse.ArgumentParser(description="Parallel Conformal Prediction Calibration for DiCache Joint-Stream")
    parser.add_argument("--prompt_file", type=str, default="prompt.json")
    parser.add_argument("--task", type=str, default="t2v-1.3B", choices=list(WAN_CONFIGS.keys()))
    parser.add_argument("--size", type=str, default="832*480", choices=list(SIZE_CONFIGS.keys()))
    parser.add_argument("--frame_num", type=int, default=None)
    parser.add_argument("--ckpt_dir", type=str, default=None)
    parser.add_argument("--offload_model", type=str2bool, default=None)
    parser.add_argument("--t5_fsdp", action="store_true", default=False)
    parser.add_argument("--t5_cpu", action="store_true", default=False)
    parser.add_argument("--dit_fsdp", action="store_true", default=False)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--base_seed", type=int, default=-1)
    parser.add_argument("--sample_solver", type=str, default='unipc', choices=['unipc', 'dpm++'])
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--sample_shift", type=float, default=None)
    parser.add_argument("--sample_guide_scale", type=float, default=5.0)
    parser.add_argument("--ret_ratio", type=float, default=0.2)
    parser.add_argument("--use_nccl", action="store_true", default=False)
    args = parser.parse_args()
    _validate_args(args)
    return args

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    args = _parse_args()
    if args.offload_model is None: args.offload_model = True 
    generate(args)