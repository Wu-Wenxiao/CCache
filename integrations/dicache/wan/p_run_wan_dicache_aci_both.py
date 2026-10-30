# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Modified for INDEPENDENT batch generation with DiCache JOINT-STREAM + ACI + Q_HAT.
import argparse
import logging
import os
import sys
import warnings
import json
import csv
import re
from datetime import datetime
from contextlib import contextmanager
import gc

warnings.filterwarnings('ignore')

import random
import math
import numpy as np

import torch
import torch.distributed as dist
import torch.cuda.amp as amp
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

import wan
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
from wan.utils.prompt_extend import DashScopePromptExpander, QwenPromptExpander
from wan.utils.utils import cache_image, cache_video, str2bool
from wan.modules.model import sinusoidal_embedding_1d
from wan.utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                               get_sampling_sigmas, retrieve_timesteps)
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

EXAMPLE_PROMPT = {
    "t2v-1.3B": {"prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."},
    "t2v-14B": {"prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."},
    "t2i-14B": {"prompt": "一个朴素端庄的美人"},
}

def sanitize_filename(prompt):
    sanitized = re.sub(r'[^\w\s-]', '', prompt)
    sanitized = sanitized.strip().replace(' ', '_')
    return sanitized[:60]

# =========================================================================
# 1. 核心注入：联合前向传播 + q_hat 查表 + ACI 动态更新
# =========================================================================
def dicache_joint_forward(
    self,
    x,
    t,
    context_cond,
    context_uncond,
    seq_len,
    clip_fea=None,
    y=None,
):
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)

    if y is not None:
        x_cat = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
    else:
        x_cat = x

    # 共享特征提取
    x_emb = [self.patch_embedding(u.unsqueeze(0)) for u in x_cat]
    grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x_emb])
    x_emb = [u.flatten(2).transpose(1, 2) for u in x_emb]
    seq_lens = torch.tensor([u.size(1) for u in x_emb], dtype=torch.long)
    assert seq_lens.max() <= seq_len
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
    
    skip_forward = False
    test_x_cond = None
    test_x_uncond = None

    if self.cnt >= int(self.num_steps * self.ret_ratio):
        # =========================================================
        # [ACI] 动态查表获取当前档位的 q_hat (适配 0-99 交替步数格式)
        # 偶数索引 (cnt*2) 对应 Cond，奇数索引 (cnt*2+1) 对应 Uncond
        # =========================================================
        q_level_str = f"{self.current_quantile_level:.2f}"
        
        # 获取当前档位的整个数组（容错回退到 0.95 或空列表）
        q_list = self.cp_q_hat_dict.get(q_level_str, self.cp_q_hat_dict.get("0.95", []))
        
        # 提取 Cond 安全垫 (索引为 cnt * 2)
        cond_idx = self.cnt * 2
        q_hat_cond = q_list[min(cond_idx, len(q_list) - 1)] if q_list else 0.0
        
        # 提取 Uncond 安全垫 (索引为 cnt * 2 + 1)
        uncond_idx = self.cnt * 2 + 1
        q_hat_uncond = q_list[min(uncond_idx, len(q_list) - 1)] if q_list else 0.0

        # 1. 探测 Cond
        test_x_cond = x_cond.clone()
        for block in self.blocks[0:self.probe_depth]:
            test_x_cond = block(test_x_cond, **kwargs_cond)
            
        delta_y_cond = (test_x_cond - self.previous_internal_states[0]).abs().mean() / self.previous_internal_states[0].abs().mean()
        
        # 加上 Cond 专属的安全垫
        self.accumulated_rel_l1_distance[0] += (delta_y_cond + q_hat_cond)
        
        if self.accumulated_rel_l1_distance[0] < self.rel_l1_thresh:
            # 2. Cond 安全，继续探测 Uncond
            test_x_uncond = x_uncond.clone()
            for block in self.blocks[0:self.probe_depth]:
                test_x_uncond = block(test_x_uncond, **kwargs_uncond)
                
            delta_y_uncond = (test_x_uncond - self.previous_internal_states[1]).abs().mean() / self.previous_internal_states[1].abs().mean()
            
            # 加上 Uncond 专属的安全垫
            self.accumulated_rel_l1_distance[1] += (delta_y_uncond + q_hat_uncond)
            
            if self.accumulated_rel_l1_distance[1] < self.rel_l1_thresh:
                # 3. 双保险通过！
                skip_forward = True
            else:
                self.accumulated_rel_l1_distance = [0.0, 0.0]
        else:
            self.accumulated_rel_l1_distance = [0.0, 0.0]

    # if self.cnt >= int(self.num_steps * self.ret_ratio):
    #     # =========================================================
    #     # [ACI] 动态查表获取当前档位的分位数 q_hat
    #     # =========================================================
    #     q_level_str = f"{self.current_quantile_level:.2f}"
    #     current_q_list = self.cp_q_hat_dict.get(q_level_str, self.cp_q_hat_dict.get("0.95"))
    #     q_idx = min(self.cnt, len(current_q_list) - 1)
    #     q_hat = current_q_list[q_idx]

    #     # 1. 探测 Cond
    #     test_x_cond = x_cond.clone()
    #     for block in self.blocks[0:self.probe_depth]:
    #         test_x_cond = block(test_x_cond, **kwargs_cond)
            
    #     delta_y_cond = (test_x_cond - self.previous_internal_states[0]).abs().mean() / self.previous_internal_states[0].abs().mean()
        
    #     # 加上共形预测的安全垫 q_hat
    #     self.accumulated_rel_l1_distance[0] += (delta_y_cond + q_hat)
        
    #     if self.accumulated_rel_l1_distance[0] < self.rel_l1_thresh:
    #         # 2. Cond 安全，继续探测 Uncond
    #         test_x_uncond = x_uncond.clone()
    #         for block in self.blocks[0:self.probe_depth]:
    #             test_x_uncond = block(test_x_uncond, **kwargs_uncond)
                
    #         delta_y_uncond = (test_x_uncond - self.previous_internal_states[1]).abs().mean() / self.previous_internal_states[1].abs().mean()
    #         self.accumulated_rel_l1_distance[1] += (delta_y_uncond + q_hat)
            
    #         if self.accumulated_rel_l1_distance[1] < self.rel_l1_thresh:
    #             # 3. 双保险通过！
    #             skip_forward = True
    #         else:
    #             self.accumulated_rel_l1_distance = [0.0, 0.0]
    #     else:
    #         self.accumulated_rel_l1_distance = [0.0, 0.0]

    # 根据跳过决定执行后续分支
    if skip_forward:
        # ======= 享受加速：跳过剩余层 =======
        if len(self.residual_window[0]) >= 2:
            current_res_ind_c = test_x_cond - x_cond
            gamma_c = ((current_res_ind_c - self.probe_residual_window[0][-2]).abs().mean() / (self.probe_residual_window[0][-1] - self.probe_residual_window[0][-2]).abs().mean()).clip(1, 2)
            x_cond_out = x_cond + self.residual_window[0][-2] + gamma_c * (self.residual_window[0][-1] - self.residual_window[0][-2])
        else:
            x_cond_out = x_cond + self.residual_cache[0]
            
        if len(self.residual_window[1]) >= 2:
            current_res_ind_u = test_x_uncond - x_uncond
            gamma_u = ((current_res_ind_u - self.probe_residual_window[1][-2]).abs().mean() / (self.probe_residual_window[1][-1] - self.probe_residual_window[1][-2]).abs().mean()).clip(1, 2)
            x_uncond_out = x_uncond + self.residual_window[1][-2] + gamma_u * (self.residual_window[1][-1] - self.residual_window[1][-2])
        else:
            x_uncond_out = x_uncond + self.residual_cache[1]
        
        self.previous_internal_states[0] = test_x_cond
        self.previous_internal_states[1] = test_x_uncond
        self.previous_input[0] = x_emb.clone()
        self.previous_input[1] = x_emb.clone()
        
        if hasattr(self, 'skipped_steps_info'):
            self.skipped_steps_info.append(f"Step {self.cnt}-JointSkip")

    else:
        # ======= 苦逼计算：跑全量剩余层 =======
        curr_x_cond = test_x_cond if test_x_cond is not None else x_cond
        blocks_cond = self.blocks[self.probe_depth:] if test_x_cond is not None else self.blocks
        for ind, block in enumerate(blocks_cond):
            curr_x_cond = block(curr_x_cond, **kwargs_cond)
            if test_x_cond is None and ind == self.probe_depth - 1:
                self.previous_internal_states[0] = curr_x_cond
        if test_x_cond is not None:
            self.previous_internal_states[0] = test_x_cond
        x_cond_out = curr_x_cond
        
        curr_x_uncond = test_x_uncond if test_x_uncond is not None else x_uncond
        blocks_uncond = self.blocks[self.probe_depth:] if test_x_uncond is not None else self.blocks
        for ind, block in enumerate(blocks_uncond):
            curr_x_uncond = block(curr_x_uncond, **kwargs_uncond)
            if test_x_uncond is None and ind == self.probe_depth - 1:
                self.previous_internal_states[1] = curr_x_uncond
        if test_x_uncond is not None:
            self.previous_internal_states[1] = test_x_uncond
        x_uncond_out = curr_x_uncond
        
        # =========================================================
        # [ACI] 在线追踪与更新 (基于真实误差的动态调整)
        # =========================================================
        if self.residual_cache[0] is not None and self.cnt >= int(self.num_steps * self.ret_ratio):
            current_residual_cond = x_cond_out - x_cond
            denom = self.residual_cache[0].abs().mean().item()
            num = (current_residual_cond - self.residual_cache[0]).abs().mean().item()
            actual_rel_diff = num / denom if denom > 0 else 0.0
            
            if actual_rel_diff > self.rel_l1_thresh:
                # 兜不住：提高防守分位数
                new_level = min(0.95, self.current_quantile_level + 0.05)
                self.current_quantile_level = round(new_level, 2)
            else:
                # 兜住了：降低防守释放潜力
                new_level = max(0.50, self.current_quantile_level - 0.05)
                self.current_quantile_level = round(new_level, 2)
        
        # 更新全套缓存账本
        self.residual_cache[0] = x_cond_out - x_cond
        self.residual_cache[1] = x_uncond_out - x_uncond
        
        self.probe_residual_cache[0] = self.previous_internal_states[0] - x_cond
        self.probe_residual_cache[1] = self.previous_internal_states[1] - x_uncond
        
        self.previous_input[0] = x_emb.clone()
        self.previous_input[1] = x_emb.clone()
        
        self.previous_output[0] = x_cond_out
        self.previous_output[1] = x_uncond_out
        
        for idx in [0, 1]:
            if len(self.residual_window[idx]) <= 2:
                self.residual_window[idx].append(self.residual_cache[idx])
                self.probe_residual_window[idx].append(self.probe_residual_cache[idx])
            else:
                self.residual_window[idx][-2] = self.residual_window[idx][-1]
                self.residual_window[idx][-1] = self.residual_cache[idx]
                self.probe_residual_window[idx][-2] = self.probe_residual_window[idx][-1]
                self.probe_residual_window[idx][-1] = self.probe_residual_cache[idx]

    # 输出层 (分别处理)
    out_c = self.head(x_cond_out, e)
    out_c = self.unpatchify(out_c, grid_sizes)
    
    out_u = self.head(x_uncond_out, e)
    out_u = self.unpatchify(out_u, grid_sizes)
    
    self.cnt += 1
    if self.cnt >= self.num_steps:
        self.cnt = 0
        self.accumulated_rel_l1_distance = [0.0, 0.0]

    return [u.float() for u in out_c], [u.float() for u in out_u]


# =========================================================================
# 2. 管道生成函数：适配联合调用 + tqdm ACI 状态展示
# =========================================================================
def t2v_generate(self, input_prompt, size=(1280, 720), frame_num=81, shift=5.0, sample_solver='unipc', sampling_steps=50, guide_scale=5.0, n_prompt="", seed=-1, offload_model=True):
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
        if offload_model: self.text_encoder.model.cpu()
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

        pbar = tqdm(timesteps)
        for _, t in enumerate(pbar):
            latent_model_input = latents
            timestep = torch.stack([t])

            self.model.to(self.device)
            # 一次性联合前向传播
            out_c_list, out_u_list = self.model(
                latent_model_input, 
                t=timestep, 
                context_cond=context, 
                context_uncond=context_null, 
                seq_len=seq_len
            )
            noise_pred_cond = out_c_list[0]
            noise_pred_uncond = out_u_list[0]

            noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)

            temp_x0 = sample_scheduler.step(noise_pred.unsqueeze(0), t, latents[0].unsqueeze(0), return_dict=False, generator=seed_g)[0]
            latents = [temp_x0.squeeze(0)]
            
            # 实时更新 tqdm 面板：ACI 档位与跳过步数
            current_q_level = getattr(self.model, 'current_quantile_level', 0.95)
            total_skips = len(getattr(self.model, 'skipped_steps_info', []))
            pbar.set_postfix({"Quantile": f"{current_q_level:.2f}", "Total_Skips": total_skips})

        x0 = latents
        if offload_model:
            self.model.cpu()
            torch.cuda.empty_cache()
        if self.rank == 0:
            videos = self.vae.decode(x0)

    del noise, latents, sample_scheduler
    if offload_model:
        gc.collect()
        torch.cuda.synchronize()
    if dist.is_initialized(): dist.barrier()

    return videos[0] if self.rank == 0 else None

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
        if offload_model: self.text_encoder.model.cpu()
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

        if offload_model: torch.cuda.empty_cache()

        self.model.to(self.device)
        pbar = tqdm(timesteps)
        for _, t in enumerate(pbar):
            latent_model_input = [latent.to(self.device)]
            timestep = torch.stack([t]).to(self.device)

            out_c_list, out_u_list = self.model(
                latent_model_input, 
                t=timestep, 
                context_cond=[context[0]], 
                context_uncond=context_null,
                seq_len=max_seq_len,
                clip_fea=clip_context,
                y=[y]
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
            del latent_model_input, timestep
            
            current_q_level = getattr(self.model, 'current_quantile_level', 0.95)
            total_skips = len(getattr(self.model, 'skipped_steps_info', []))
            pbar.set_postfix({"Quantile": f"{current_q_level:.2f}", "Total_Skips": total_skips})

        if offload_model:
            self.model.cpu()
            torch.cuda.empty_cache()

        if self.rank == 0:
            videos = self.vae.decode(x0)

    del noise, latent, sample_scheduler
    if offload_model:
        gc.collect()
        torch.cuda.synchronize()
    if dist.is_initialized(): dist.barrier()

    return videos[0] if self.rank == 0 else None


# =========================================================================
# 3. 初始化配置与执行环境
# =========================================================================
def _validate_args(args):
    assert args.ckpt_dir is not None, "Please specify the checkpoint directory."
    assert args.task in WAN_CONFIGS, f"Unsupport task: {args.task}"
    assert args.prompt_file is not None and os.path.exists(args.prompt_file), "Please specify a valid prompt JSON file."
    
    # 增加对字典 json 文件的断言
    assert args.q_hat_json is not None and os.path.exists(args.q_hat_json), "Please specify a valid q_hat JSON file for ACI."

    if args.sample_steps is None:
        args.sample_steps = 40 if "i2v" in args.task else 50
    if args.sample_shift is None:
        args.sample_shift = 5.0
        if "i2v" in args.task and args.size in ["832*480", "480*832"]: args.sample_shift = 3.0
        elif "flf2v" in args.task or "vace" in args.task: args.sample_shift = 16
    if args.frame_num is None:
        args.frame_num = 1 if "t2i" in args.task else 81

    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(0, sys.maxsize)
    assert args.size in SUPPORTED_SIZES[args.task], f"Unsupport size {args.size}"
    os.makedirs(args.out_dir, exist_ok=True)

def _parse_args():
    parser = argparse.ArgumentParser(description="Generate video using Wan with DiCache (Batch Independent Mode + ACI)")
    parser.add_argument("--task", type=str, default="t2v-1.3B", choices=list(WAN_CONFIGS.keys()))
    parser.add_argument("--size", type=str, default="832*480")
    parser.add_argument("--frame_num", type=int, default=81)
    parser.add_argument("--ckpt_dir", type=str, default="./ckpt/Wan2.1-T2V-1.3B-Original")
    parser.add_argument("--offload_model", type=str2bool, default=None)
    parser.add_argument("--ulysses_size", type=int, default=1)
    parser.add_argument("--ring_size", type=int, default=1)
    parser.add_argument("--t5_fsdp", action="store_true", default=False)
    parser.add_argument("--t5_cpu", action="store_true", default=False)
    parser.add_argument("--dit_fsdp", action="store_true", default=False)
    
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="./outputs")
    parser.add_argument("--num_iterations", type=int, default=1)
    
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--use_prompt_extend", action="store_true", default=False)
    parser.add_argument("--prompt_extend_method", type=str, default="local_qwen", choices=["dashscope", "local_qwen"])
    parser.add_argument("--prompt_extend_model", type=str, default=None)
    parser.add_argument("--prompt_extend_target_lang", type=str, default="zh", choices=["zh", "en"])
    parser.add_argument("--base_seed", type=int, default=-1)
    parser.add_argument("--sample_solver", type=str, default='unipc', choices=['unipc', 'dpm++'])
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--sample_shift", type=float, default=None)
    parser.add_argument("--sample_guide_scale", type=float, default=5.0)
    
    # DiCache 参数
    parser.add_argument("--rel_l1_thresh", type=float, default=0.08)
    parser.add_argument("--ret_ratio", type=float, default=0.2)
    
    # ACI 与 CP 参数
    parser.add_argument("--q_hat_json", type=str, required=True, help="Path to q_hat dictionary JSON file.")
    parser.add_argument("--init_q", type=float, default=0.95, help="Initial Quantile level (e.g., 0.95)")
        
    args = parser.parse_args()
    _validate_args(args)
    return args

def _init_logging(rank):
    logging.basicConfig(
        level=logging.INFO,
        format=f"[Rank {rank}] [%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(stream=sys.stdout)],
        force=True
    )

def setup_dicache(pipeline, args):
    pipeline.model.__class__.forward = dicache_joint_forward
    pipeline.model.__class__.cnt = 0
    pipeline.model.__class__.probe_depth = 1 
    pipeline.model.__class__.num_steps = args.sample_steps 
    pipeline.model.__class__.rel_l1_thresh = args.rel_l1_thresh
    pipeline.model.__class__.accumulated_rel_l1_distance = [0.0, 0.0]
    pipeline.model.__class__.ret_ratio = args.ret_ratio
    pipeline.model.__class__.residual_cache = [None, None]
    pipeline.model.__class__.probe_residual_cache = [None, None]
    pipeline.model.__class__.residual_window = [[], []]
    pipeline.model.__class__.probe_residual_window = [[], []]
    pipeline.model.__class__.previous_internal_states = [None, None]
    pipeline.model.__class__.previous_input = [None, None]
    pipeline.model.__class__.previous_output = [None, None]
    pipeline.model.__class__.skipped_steps_info = []
    
    # 【加载字典及初始化 ACI】
    with open(args.q_hat_json, 'r') as f:
        pipeline.model.__class__.cp_q_hat_dict = json.load(f)
    pipeline.model.__class__.current_quantile_level = args.init_q


def generate(args):
    global_rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank
    _init_logging(global_rank)

    logging.info(f"Initialized process: Global Rank {global_rank}, Local Rank {local_rank}, World Size {world_size}")
    torch.cuda.set_device(local_rank)

    if args.offload_model is None: args.offload_model = True 

    is_cooperative = args.t5_fsdp or args.dit_fsdp or args.ulysses_size > 1 or args.ring_size > 1

    if is_cooperative:
        dist.init_process_group(backend="nccl", init_method="env://", rank=global_rank, world_size=world_size)
        model_rank = global_rank 
        if args.ulysses_size > 1 or args.ring_size > 1:
            assert args.ulysses_size * args.ring_size == world_size
            from xfuser.core.distributed import init_distributed_environment, initialize_model_parallel
            init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
            initialize_model_parallel(sequence_parallel_degree=dist.get_world_size(), ring_degree=args.ring_size, ulysses_degree=args.ulysses_size)
    else:
        model_rank = 0 

    if dist.is_initialized():
        base_seed = [args.base_seed] if global_rank == 0 else [None]
        dist.broadcast_object_list(base_seed, src=0)
        args.base_seed = base_seed[0]

    json_data = []
    try:
        with open(args.prompt_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        logging.info(f"Loaded {len(json_data)} tasks from JSON.")
    except Exception as e:
        logging.error(f"Error reading JSON: {e}")
        sys.exit(1)

    cfg = WAN_CONFIGS[args.task]
    is_i2v = "i2v" in args.task
    
    pipeline_kwargs = {
        "config": cfg, "checkpoint_dir": args.ckpt_dir, "device_id": device,
        "rank": model_rank, "t5_fsdp": args.t5_fsdp, "dit_fsdp": args.dit_fsdp,
        "use_usp": (args.ulysses_size > 1 or args.ring_size > 1), "t5_cpu": args.t5_cpu,
    }

    logging.info(f"Rank {global_rank}: Creating Wan Pipeline.")
    if not is_i2v:
        pipeline = wan.WanT2V(**pipeline_kwargs)
        pipeline.__class__.generate = t2v_generate
    else:
        pipeline = wan.WanI2V(**pipeline_kwargs)
        pipeline.__class__.generate = i2v_generate

    setup_dicache(pipeline, args)

    prompt_expander = None
    if args.use_prompt_extend:
        if args.prompt_extend_method == "dashscope": prompt_expander = DashScopePromptExpander(model_name=args.prompt_extend_model, is_vl=is_i2v)
        elif args.prompt_extend_method == "local_qwen": prompt_expander = QwenPromptExpander(model_name=args.prompt_extend_model, is_vl=is_i2v, device=device)

    num_prompts = len(json_data)
    iterations_per_prompt = args.num_iterations
    total_jobs = num_prompts * iterations_per_prompt
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ========= 新增一行这句日志 =========
    logging.info(f"Rank {global_rank} will process approximately {math.ceil(total_jobs / world_size)} tasks.")

    for job_idx in range(total_jobs):
        if not is_cooperative:
            if job_idx % world_size != global_rank:
                continue
        else:
            dp_group_size = args.ulysses_size * args.ring_size
            dp_world_size = world_size // dp_group_size
            dp_rank = global_rank // dp_group_size
            if job_idx % dp_world_size != dp_rank:
                continue

        prompt_idx = job_idx // iterations_per_prompt
        iter_idx = job_idx % iterations_per_prompt
        
        item = json_data[prompt_idx]
        current_prompt = item.get('prompt_en', item.get('prompt', args.prompt))
        current_image = item.get('image', args.image)
        
        current_index = item.get("index", f"{job_idx}")
        # current_seed = args.base_seed + int(current_index) if current_index.isdigit() else args.base_seed
        current_seed = args.base_seed
        
        safe_prompt_name = sanitize_filename(current_prompt)
        suffix = '.png' if "t2i" in args.task else '.mp4'
        save_filename = f"{safe_prompt_name}-{iter_idx}{suffix}"
        save_path = os.path.join(args.out_dir, save_filename)

        if is_cooperative:
            cp_rank = global_rank % (args.ulysses_size * args.ring_size)
            should_save = (cp_rank == 0)
        else:
            should_save = True

        if should_save and os.path.exists(save_path):
            logging.info(f"Skipping {save_filename}, file already exists.")
            continue

        logging.info(f"Generating [{prompt_idx}/{num_prompts}] (Iter {iter_idx}): {current_prompt[:40]}... | Seed: {current_seed}")

        try:
            final_prompt = current_prompt
            img = None
            if is_i2v:
                if current_image is not None: img = Image.open(current_image).convert("RGB")
                else: raise ValueError(f"Task {args.task} requires an image, but none provided.")

            if args.use_prompt_extend and prompt_expander is not None:
                ext_out = prompt_expander(current_prompt, image=img, tar_lang=args.prompt_extend_target_lang, seed=current_seed)
                if ext_out.status: final_prompt = ext_out.prompt

            # =================================================================
            # 【每次生成新视频前，清洗与重置所有动态追踪状态】
            # =================================================================
            pipeline.model.cnt = 0
            pipeline.model.accumulated_rel_l1_distance = [0.0, 0.0]
            pipeline.model.residual_cache = [None, None]
            pipeline.model.probe_residual_cache = [None, None]
            pipeline.model.residual_window = [[], []]
            pipeline.model.probe_residual_window = [[], []]
            pipeline.model.previous_internal_states = [None, None]
            pipeline.model.previous_input = [None, None]
            pipeline.model.previous_output = [None, None]
            pipeline.model.skipped_steps_info = []
            pipeline.model.current_quantile_level = args.init_q # 重置回初始档位

            if not is_i2v:
                video = pipeline.generate(
                    final_prompt, size=SIZE_CONFIGS[args.size], frame_num=args.frame_num,
                    shift=args.sample_shift, sample_solver=args.sample_solver,
                    sampling_steps=args.sample_steps, guide_scale=args.sample_guide_scale,
                    seed=current_seed, offload_model=args.offload_model
                )
            else:
                video = pipeline.generate(
                    final_prompt, img, max_area=MAX_AREA_CONFIGS[args.size], frame_num=args.frame_num,
                    shift=args.sample_shift, sample_solver=args.sample_solver,
                    sampling_steps=args.sample_steps, guide_scale=args.sample_guide_scale,
                    seed=current_seed, offload_model=args.offload_model
                )

            if video is None or not should_save:
                continue

            # =================================================================
            # 记录执行结果
            # =================================================================
            skipped_info = pipeline.model.skipped_steps_info
            total_passes = args.sample_steps
            skip_rate = (len(skipped_info) / total_passes) * 100 if total_passes > 0 else 0
            
            logging.info(f"--- DiCache Skip Report for Iter {iter_idx} ---")
            logging.info(f"Total Skipped Passes: {len(skipped_info)} / {total_passes} ({skip_rate:.1f}%)")
            logging.info(f"Skipped Details: {', '.join(skipped_info)}")
            logging.info(f"--------------------------------------------------")

            csv_path = os.path.join(args.out_dir, f"dicache_skip_stats_rank_{global_rank}_{run_timestamp}.csv")
            file_exists = os.path.exists(csv_path)
            
            with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Prompt", "Filename", "Total_Passes", "Skipped_Passes", "Skip_Rate", "Skipped_Details"])
                writer.writerow([current_prompt, save_filename, total_passes, len(skipped_info), f"{skip_rate:.2f}%", ", ".join(skipped_info)])

            if "t2i" in args.task:
                cache_image(tensor=video.squeeze(1)[None], save_file=save_path, nrow=1, normalize=True, value_range=(-1, 1))
            else:
                cache_video(tensor=video[None], save_file=save_path, fps=cfg.sample_fps, nrow=1, normalize=True, value_range=(-1, 1))

            logging.info(f"Successfully saved {save_path}")

        except Exception as e:
            logging.error(f"Error processing item {prompt_idx}: {e}")

    logging.info(f"Process {global_rank} finished its assigned tasks.")

if __name__ == "__main__":
    args = _parse_args()
    generate(args)