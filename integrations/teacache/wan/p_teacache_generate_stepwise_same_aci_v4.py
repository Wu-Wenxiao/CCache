# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Modified for INDEPENDENT batch generation with TeaCache.
import argparse
from datetime import datetime
import logging
import os
import sys
import warnings
import json
import re
import csv
warnings.filterwarnings('ignore')

import torch, random
import torch.distributed as dist
from PIL import Image

import wan
from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, MAX_AREA_CONFIGS, SUPPORTED_SIZES
from wan.utils.prompt_extend import DashScopePromptExpander, QwenPromptExpander
from wan.utils.utils import cache_video, cache_image, str2bool

import gc
from contextlib import contextmanager
import torchvision.transforms.functional as TF
import torch.cuda.amp as amp
import numpy as np
import math
from wan.modules.model import sinusoidal_embedding_1d
from wan.utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                               get_sampling_sigmas, retrieve_timesteps)
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from tqdm import tqdm

# ==========================================
# 保持原有的 t2v_generate 和 i2v_generate 和 teacache_forward 不变
# (此处为了节省版面直接引用你提供的函数定义)
# ==========================================

def t2v_generate(self,
                 input_prompt,
                 size=(1280, 720),
                 frame_num=81,
                 shift=5.0,
                 sample_solver='unipc',
                 sampling_steps=50,
                 guide_scale=5.0,
                 n_prompt="",
                 seed=-1,
                 offload_model=True):
        r"""
        Generates video frames from text prompt using diffusion process.

        Args:
            input_prompt (`str`):
                Text prompt for content generation
            size (tupele[`int`], *optional*, defaults to (1280,720)):
                Controls video resolution, (width,height).
            frame_num (`int`, *optional*, defaults to 81):
                How many frames to sample from a video. The number should be 4n+1
            shift (`float`, *optional*, defaults to 5.0):
                Noise schedule shift parameter. Affects temporal dynamics
            sample_solver (`str`, *optional*, defaults to 'unipc'):
                Solver used to sample the video.
            sampling_steps (`int`, *optional*, defaults to 40):
                Number of diffusion sampling steps. Higher values improve quality but slow generation
            guide_scale (`float`, *optional*, defaults 5.0):
                Classifier-free guidance scale. Controls prompt adherence vs. creativity
            n_prompt (`str`, *optional*, defaults to ""):
                Negative prompt for content exclusion. If not given, use `config.sample_neg_prompt`
            seed (`int`, *optional*, defaults to -1):
                Random seed for noise generation. If -1, use random seed.
            offload_model (`bool`, *optional*, defaults to True):
                If True, offloads models to CPU during generation to save VRAM

        Returns:
            torch.Tensor:
                Generated video frames tensor. Dimensions: (C, N H, W) where:
                - C: Color channels (3 for RGB)
                - N: Number of frames (81)
                - H: Frame height (from size)
                - W: Frame width from size)
        """
        # preprocess
        F = frame_num
        target_shape = (self.vae.model.z_dim, (F - 1) // self.vae_stride[0] + 1,
                        size[1] // self.vae_stride[1],
                        size[0] // self.vae_stride[2])

        seq_len = math.ceil((target_shape[2] * target_shape[3]) /
                            (self.patch_size[1] * self.patch_size[2]) *
                            target_shape[1] / self.sp_size) * self.sp_size

        if n_prompt == "":
            n_prompt = self.sample_neg_prompt
        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)

        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([input_prompt], self.device)
            context_null = self.text_encoder([n_prompt], self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder([input_prompt], torch.device('cpu'))
            context_null = self.text_encoder([n_prompt], torch.device('cpu'))
            context = [t.to(self.device) for t in context]
            context_null = [t.to(self.device) for t in context_null]

        noise = [
            torch.randn(
                target_shape[0],
                target_shape[1],
                target_shape[2],
                target_shape[3],
                dtype=torch.float32,
                device=self.device,
                generator=seed_g)
        ]

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, 'no_sync', noop_no_sync)

        # evaluation mode
        with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():

            if sample_solver == 'unipc':
                sample_scheduler = FlowUniPCMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1,
                    use_dynamic_shifting=False)
                sample_scheduler.set_timesteps(
                    sampling_steps, device=self.device, shift=shift)
                timesteps = sample_scheduler.timesteps
            elif sample_solver == 'dpm++':
                sample_scheduler = FlowDPMSolverMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1,
                    use_dynamic_shifting=False)
                sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
                timesteps, _ = retrieve_timesteps(
                    sample_scheduler,
                    device=self.device,
                    sigmas=sampling_sigmas)
            else:
                raise NotImplementedError("Unsupported solver.")

            # sample videos
            latents = noise

            arg_c = {'context': context, 'seq_len': seq_len}
            arg_null = {'context': context_null, 'seq_len': seq_len}

            # for _, t in enumerate(tqdm(timesteps)):
            #     latent_model_input = latents
            pbar = tqdm(timesteps)
            for _, t in enumerate(pbar):
                latent_model_input = latents
                timestep = [t]

                timestep = torch.stack(timestep)

                self.model.to(self.device)
                noise_pred_cond = self.model(
                    latent_model_input, t=timestep, **arg_c)[0]
                noise_pred_uncond = self.model(
                    latent_model_input, t=timestep, **arg_null)[0]

                noise_pred = noise_pred_uncond + guide_scale * (
                    noise_pred_cond - noise_pred_uncond)

                temp_x0 = sample_scheduler.step(
                    noise_pred.unsqueeze(0),
                    t,
                    latents[0].unsqueeze(0),
                    return_dict=False,
                    generator=seed_g)[0]
                latents = [temp_x0.squeeze(0)]
                # =======================================================
                # [修改] 实时显示 ACI 动态分位数档位
                # =======================================================
                if getattr(self.model, 'enable_teacache', False):
                    current_q_level = getattr(self.model, 'current_quantile_level', 0.95)
                    total_skips = len(getattr(self.model, 'skipped_steps_info', []))
                    pbar.set_postfix({"Quantile": f"{current_q_level:.2f}", "Total_Skips": total_skips})

            x0 = latents
            if offload_model:
                self.model.cpu()
                torch.cuda.empty_cache()
            if self.rank == 0:
                videos = self.vae.decode(x0)

        del noise, latents
        del sample_scheduler
        if offload_model:
            gc.collect()
            torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        return videos[0] if self.rank == 0 else None



def i2v_generate(self,
                 input_prompt,
                 img,
                 max_area=720 * 1280,
                 frame_num=81,
                 shift=5.0,
                 sample_solver='unipc',
                 sampling_steps=40,
                 guide_scale=5.0,
                 n_prompt="",
                 seed=-1,
                 offload_model=True):
        r"""
        Generates video frames from input image and text prompt using diffusion process.

        Args:
            input_prompt (`str`):
                Text prompt for content generation.
            img (PIL.Image.Image):
                Input image tensor. Shape: [3, H, W]
            max_area (`int`, *optional*, defaults to 720*1280):
                Maximum pixel area for latent space calculation. Controls video resolution scaling
            frame_num (`int`, *optional*, defaults to 81):
                How many frames to sample from a video. The number should be 4n+1
            shift (`float`, *optional*, defaults to 5.0):
                Noise schedule shift parameter. Affects temporal dynamics
                [NOTE]: If you want to generate a 480p video, it is recommended to set the shift value to 3.0.
            sample_solver (`str`, *optional*, defaults to 'unipc'):
                Solver used to sample the video.
            sampling_steps (`int`, *optional*, defaults to 40):
                Number of diffusion sampling steps. Higher values improve quality but slow generation
            guide_scale (`float`, *optional*, defaults 5.0):
                Classifier-free guidance scale. Controls prompt adherence vs. creativity
            n_prompt (`str`, *optional*, defaults to ""):
                Negative prompt for content exclusion. If not given, use `config.sample_neg_prompt`
            seed (`int`, *optional*, defaults to -1):
                Random seed for noise generation. If -1, use random seed
            offload_model (`bool`, *optional*, defaults to True):
                If True, offloads models to CPU during generation to save VRAM

        Returns:
            torch.Tensor:
                Generated video frames tensor. Dimensions: (C, N H, W) where:
                - C: Color channels (3 for RGB)
                - N: Number of frames (81)
                - H: Frame height (from max_area)
                - W: Frame width from max_area)
        """
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(self.device)

        F = frame_num
        h, w = img.shape[1:]
        aspect_ratio = h / w
        lat_h = round(
            np.sqrt(max_area * aspect_ratio) // self.vae_stride[1] //
            self.patch_size[1] * self.patch_size[1])
        lat_w = round(
            np.sqrt(max_area / aspect_ratio) // self.vae_stride[2] //
            self.patch_size[2] * self.patch_size[2])
        h = lat_h * self.vae_stride[1]
        w = lat_w * self.vae_stride[2]

        max_seq_len = ((F - 1) // self.vae_stride[0] + 1) * lat_h * lat_w // (
            self.patch_size[1] * self.patch_size[2])
        max_seq_len = int(math.ceil(max_seq_len / self.sp_size)) * self.sp_size

        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)
        noise = torch.randn(
            self.vae.model.z_dim, 
            (F - 1) // self.vae_stride[0] + 1,
            lat_h,
            lat_w,
            dtype=torch.float32,
            generator=seed_g,
            device=self.device)

        msk = torch.ones(1, F, lat_h, lat_w, device=self.device)
        msk[:, 1:] = 0
        msk = torch.concat([
            torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]
        ],
                           dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]

        if n_prompt == "":
            n_prompt = self.sample_neg_prompt

        # preprocess
        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([input_prompt], self.device)
            context_null = self.text_encoder([n_prompt], self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder([input_prompt], torch.device('cpu'))
            context_null = self.text_encoder([n_prompt], torch.device('cpu'))
            context = [t.to(self.device) for t in context]
            context_null = [t.to(self.device) for t in context_null]

        self.clip.model.to(self.device)
        clip_context = self.clip.visual([img[:, None, :, :]])
        if offload_model:
            self.clip.model.cpu()

        y = self.vae.encode([
            torch.concat([
                torch.nn.functional.interpolate(
                    img[None].cpu(), size=(h, w), mode='bicubic').transpose(
                        0, 1),
                torch.zeros(3, F-1, h, w)
            ],
                         dim=1).to(self.device)
        ])[0]
        y = torch.concat([msk, y])

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, 'no_sync', noop_no_sync)

        # evaluation mode
        with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():

            if sample_solver == 'unipc':
                sample_scheduler = FlowUniPCMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1,
                    use_dynamic_shifting=False)
                sample_scheduler.set_timesteps(
                    sampling_steps, device=self.device, shift=shift)
                timesteps = sample_scheduler.timesteps
            elif sample_solver == 'dpm++':
                sample_scheduler = FlowDPMSolverMultistepScheduler(
                    num_train_timesteps=self.num_train_timesteps,
                    shift=1,
                    use_dynamic_shifting=False)
                sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
                timesteps, _ = retrieve_timesteps(
                    sample_scheduler,
                    device=self.device,
                    sigmas=sampling_sigmas)
            else:
                raise NotImplementedError("Unsupported solver.")

            # sample videos
            latent = noise

            arg_c = {
                'context': [context[0]],
                'clip_fea': clip_context,
                'seq_len': max_seq_len,
                'y': [y],
                # 'cond_flag': True,
            }

            arg_null = {
                'context': context_null,
                'clip_fea': clip_context,
                'seq_len': max_seq_len,
                'y': [y],
                # 'cond_flag': False,
            }

            if offload_model:
                torch.cuda.empty_cache()

            # self.model.to(self.device)
            # for _, t in enumerate(tqdm(timesteps)):
            #     latent_model_input = [latent.to(self.device)]
            self.model.to(self.device)
            pbar = tqdm(timesteps)
            for _, t in enumerate(pbar):
                latent_model_input = [latent.to(self.device)]
                timestep = [t]

                timestep = torch.stack(timestep).to(self.device)

                noise_pred_cond = self.model(
                    latent_model_input, t=timestep, **arg_c)[0].to(
                        torch.device('cpu') if offload_model else self.device)
                if offload_model:
                    torch.cuda.empty_cache()
                noise_pred_uncond = self.model(
                    latent_model_input, t=timestep, **arg_null)[0].to(
                        torch.device('cpu') if offload_model else self.device)
                if offload_model:
                    torch.cuda.empty_cache()

                noise_pred = noise_pred_uncond + guide_scale * (
                    noise_pred_cond - noise_pred_uncond)

                latent = latent.to(
                    torch.device('cpu') if offload_model else self.device)

                temp_x0 = sample_scheduler.step(
                    noise_pred.unsqueeze(0),
                    t,
                    latent.unsqueeze(0),
                    return_dict=False,
                    generator=seed_g)[0]
                latent = temp_x0.squeeze(0)

                x0 = [latent.to(self.device)]
                del latent_model_input, timestep
                # =======================================================
                # [修改] 实时显示 ACI 动态分位数档位
                # =======================================================
                if getattr(self.model, 'enable_teacache', False):
                    current_q_level = getattr(self.model, 'current_quantile_level', 0.95)
                    total_skips = len(getattr(self.model, 'skipped_steps_info', []))
                    pbar.set_postfix({"Quantile": f"{current_q_level:.2f}", "Total_Skips": total_skips})

            if offload_model:
                self.model.cpu()
                torch.cuda.empty_cache()

            if self.rank == 0:
                videos = self.vae.decode(x0)

        del noise, latent
        del sample_scheduler
        if offload_model:
            gc.collect()
            torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        return videos[0] if self.rank == 0 else None



def teacache_forward(
    self,
    x,
    t,
    context,
    seq_len,
    clip_fea=None,
    y=None,
):
    r"""
    Forward pass through the diffusion model

    Args:
        x (List[Tensor]):
            List of input video tensors, each with shape [C_in, F, H, W]
        t (Tensor):
            Diffusion timesteps tensor of shape [B]
        context (List[Tensor]):
            List of text embeddings each with shape [L, C]
        seq_len (`int`):
            Maximum sequence length for positional encoding
        clip_fea (Tensor, *optional*):
            CLIP image features for image-to-video mode
        y (List[Tensor], *optional*):
            Conditional video inputs for image-to-video mode, same shape as x

    Returns:
        List[Tensor]:
            List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
    """
    if self.model_type == 'i2v':
        assert clip_fea is not None and y is not None
    # params
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)

    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

    # embeddings
    x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat([
        torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                    dim=1) for u in x
    ])

    # time embeddings
    with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t).float())
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32

    # context
    context_lens = None
    context = self.text_embedding(
        torch.stack([
            torch.cat(
                [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
            for u in context
        ]))

    if clip_fea is not None:
        context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
        context = torch.concat([context_clip, context], dim=1)

    # arguments
    kwargs = dict(
        e=e0,
        seq_lens=seq_lens,
        grid_sizes=grid_sizes,
        freqs=self.freqs,
        context=context,
        context_lens=context_lens)
        
    if self.enable_teacache:
        modulated_inp = e0 if self.use_ref_steps else e
        # teacache
        # =================================================================
        # 【修改核心】：两者取或 (OR) 的同步决策逻辑
        # =================================================================
        if self.cnt % 2 == 0: # even -> conditon (主控室：替双流同时算账)
            self.is_even = True
            
            if self.cnt < self.ret_steps or self.cnt >= self.cutoff_steps:
                should_calc_even = True
                self.accumulated_rel_l1_distance_even = 0
                self.accumulated_rel_l1_distance_odd = 0 # 强制同步重置
            else:
                # 1. 计算共同的 input_diff 和基础预测值 (因为在同一个扩散步 t，e0 是一样的)
                input_diff = ((modulated_inp - self.previous_e0_even).abs().mean() / self.previous_e0_even.abs().mean()).cpu().item()
                rescale_func = np.poly1d(self.coefficients)
                pred_diff = rescale_func(input_diff)

                # [新增] 记录当前的 pred_diff，供 ACI 事后检验用
                self.last_pred_diff = pred_diff

                # 2. 【核心修改】动态查表获取当前档位的分位数列表
                q_level_str = f"{self.current_quantile_level:.2f}"
                # 容错：如果找不到对应键，默认回退到 0.8 的高优防守档位
                current_q_list = self.cp_q_hat_dict.get(q_level_str, self.cp_q_hat_dict.get("0.95"))
                
                cond_idx = min(self.cnt, len(current_q_list) - 1)
                uncond_idx = min(self.cnt + 1, len(current_q_list) - 1)
                
                # 直接取出精确的分位数安全垫，不再需要 multiplier
                q_hat_cond = current_q_list[cond_idx]
                q_hat_uncond = current_q_list[uncond_idx]

                # 3. 分别累加各自的“最坏情况”账单
                self.accumulated_rel_l1_distance_even += (pred_diff + q_hat_cond)
                self.accumulated_rel_l1_distance_odd += (pred_diff + q_hat_uncond)

                # 4. 【OR 逻辑判断】: 只要有一个流击穿了阈值，就必须强制计算
                is_cond_safe = self.accumulated_rel_l1_distance_even < self.teacache_thresh
                is_uncond_safe = self.accumulated_rel_l1_distance_odd < self.teacache_thresh

                if is_cond_safe and is_uncond_safe:
                    should_calc_even = False # 两者都很安全，允许跳过
                else:
                    should_calc_even = True  # 其中一个爆了，必须计算
                    # 共同清空账本，保持同步
                    self.accumulated_rel_l1_distance_even = 0
                    self.accumulated_rel_l1_distance_odd = 0

            # 将这一步的综合决策保存下来，强加给接下来的 Odd 流
            self.sync_should_calc = should_calc_even
            
            # 同时更新两者的参考特征
            self.previous_e0_even = modulated_inp.clone()
            self.previous_e0_odd = modulated_inp.clone() 

        else: # odd -> unconditon (纯执行层，不自己做决策)
            self.is_even = False
            # 直接严格执行 Even 层做出的 "取或" 综合决定
            should_calc_odd = getattr(self, 'sync_should_calc', True)
            
            # 无需更新 self.previous_e0_odd，因为在上面 Even 层已经替它更新过了

    if self.enable_teacache: 
        if self.is_even:
            if not should_calc_even:
                x += self.previous_residual_even
                # [记录条件跳过步数]
                if hasattr(self, 'skipped_steps_info'):
                    self.skipped_steps_info.append(f"Step {self.cnt//2}-Cond")
            else:
                ori_x = x.clone()
                for block in self.blocks:
                    x = block(x, **kwargs)
                # self.previous_residual_even = x - ori_x
                current_residual = x - ori_x
                
                # =======================================================
                # [新增核心] ACI 在线追踪与更新 (动态分位数档位版)
                # =======================================================
                if self.previous_residual_even is not None and self.cnt >= self.ret_steps:
                    
                    # 1. 计算真实的“多步相对直线位移”
                    denom = self.previous_residual_even.abs().mean().item()
                    num = (current_residual - self.previous_residual_even).abs().mean().item()
                    actual_rel_diff = num / denom if denom > 0 else 0.0
                    
                    # 2. 终极 PK：物理真实误差 VS 用户容忍底线 (teacache_thresh)
                    if actual_rel_diff > self.teacache_thresh:
                        # 没兜住：跳步过多，误差超标！提高分位数防守等级 (+0.05)
                        new_level = min(0.95, self.current_quantile_level + 0.05)
                        self.current_quantile_level = round(new_level, 2)
                    else:
                        # 兜住了：处于安全区。降低分位数防守等级，释放加速潜力 (-0.05)
                        new_level = max(0.50, self.current_quantile_level - 0.05)
                        self.current_quantile_level = round(new_level, 2)
                        
                self.previous_residual_even = current_residual
        else:
            if not should_calc_odd:
                x += self.previous_residual_odd
                if hasattr(self, 'skipped_steps_info'):
                    self.skipped_steps_info.append(f"Step {self.cnt//2}-Uncond")
            else:
                ori_x = x.clone()
                for block in self.blocks:
                    x = block(x, **kwargs)
                self.previous_residual_odd = x - ori_x
    
    else:
        for block in self.blocks:
            x = block(x, **kwargs)

    # head
    x = self.head(x, e)

    # unpatchify
    x = self.unpatchify(x, grid_sizes)
    self.cnt += 1
    if self.cnt >= self.num_steps:
        self.cnt = 0
    return [u.float() for u in x]

# ==========================================

def sanitize_filename(prompt):
    sanitized = re.sub(r'[^\w\s-]', '', prompt)
    sanitized = sanitized.strip().replace(' ', '_')
    return sanitized[:60]

# ==========================================

def _validate_args(args):
    assert args.ckpt_dir is not None, "Please specify the checkpoint directory."
    assert args.task in WAN_CONFIGS, f"Unsupport task: {args.task}"
    assert args.prompt_json is not None and os.path.exists(args.prompt_json), "Please specify a valid prompt JSON file."

    if args.sample_steps is None:
        args.sample_steps = 40 if "i2v" in args.task else 50

    if args.sample_shift is None:
        args.sample_shift = 5.0
        if "i2v" in args.task and args.size in ["832*480", "480*832"]:
            args.sample_shift = 3.0

    if args.frame_num is None:
        args.frame_num = 1 if "t2i" in args.task else 81

    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(0, sys.maxsize)
    assert args.size in SUPPORTED_SIZES[args.task], f"Unsupport size {args.size}"

    os.makedirs(args.output_dir, exist_ok=True)

def _parse_args():
    parser = argparse.ArgumentParser(description="Generate video using Wan with TeaCache (Batch Independent Mode)")
    parser.add_argument("--task", type=str, default="t2v-14B", choices=list(WAN_CONFIGS.keys()))
    parser.add_argument("--size", type=str, default="1280*720", choices=list(SIZE_CONFIGS.keys()))
    parser.add_argument("--frame_num", type=int, default=None)
    parser.add_argument("--ckpt_dir", type=str, default=None)
    parser.add_argument("--offload_model", type=str2bool, default=None)
    parser.add_argument("--ulysses_size", type=int, default=1)
    parser.add_argument("--ring_size", type=int, default=1)
    parser.add_argument("--t5_fsdp", action="store_true", default=False)
    parser.add_argument("--t5_cpu", action="store_true", default=False)
    parser.add_argument("--dit_fsdp", action="store_true", default=False)
    
    # 批量参数
    parser.add_argument("--prompt_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./batch_results")
    parser.add_argument("--num_iterations", type=int, default=1)
    parser.add_argument("--init_q", type=float, default=0.95)

    # 生成与 TeaCache 参数
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--use_prompt_extend", action="store_true", default=False)
    parser.add_argument("--prompt_extend_method", type=str, default="local_qwen", choices=["dashscope", "local_qwen"])
    parser.add_argument("--prompt_extend_model", type=str, default=None)
    parser.add_argument("--prompt_extend_target_lang", type=str, default="ch", choices=["ch", "en"])
    parser.add_argument("--base_seed", type=int, default=-1)
    parser.add_argument("--sample_solver", type=str, default='unipc', choices=['unipc', 'dpm++'])
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--sample_shift", type=float, default=None)
    parser.add_argument("--sample_guide_scale", type=float, default=5.0)
    parser.add_argument("--teacache_thresh", type=float, default=0.2, help="0.1 for 2.0x speedup -- 0.2 for 3.0x speedup")
    parser.add_argument("--use_ret_steps", action="store_true", default=False)

    # cp
    parser.add_argument("--q_hat_json", type=str, default=None, help="")
    # parser.add_argument("--cp_q_hat_cond", type=float, default=0.0, help="")
    # parser.add_argument("--cp_q_hat_uncond", type=float, default=0.0, help="")
        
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

def setup_teacache(model_instance, args):
    """统一配置 TeaCache 的参数"""
    model_instance.model.__class__.enable_teacache = True
    model_instance.model.__class__.forward = teacache_forward
    
    model_instance.model.__class__.num_steps = args.sample_steps * 2
    model_instance.model.__class__.teacache_thresh = args.teacache_thresh
    model_instance.model.__class__.use_ref_steps = args.use_ret_steps

    # =======================================================
    # [新增] 将 CP 边界参数挂载到模型类
    # =======================================================
    with open(args.q_hat_json, 'r') as f:
        q_hat_data = json.load(f)
    
    # 【修改】：直接挂载整个包含所有档位的字典
    model_instance.model.__class__.cp_q_hat_dict = q_hat_data
    model_instance.model.__class__.cnt = 0
    model_instance.model.__class__.accumulated_rel_l1_distance_even = 0
    model_instance.model.__class__.accumulated_rel_l1_distance_odd = 0
    model_instance.model.__class__.previous_e0_even = None
    model_instance.model.__class__.previous_e0_odd = None
    model_instance.model.__class__.previous_residual_even = None
    model_instance.model.__class__.previous_residual_odd = None
    
    # =======================================================
    # [修改] ACI 自适应分位数档位状态
    # =======================================================
    # 初始档位设为最高防守 0.8，浮点数运算容易有精度问题，我们用 round 控制
    model_instance.model.__class__.current_quantile_level = args.init_q
    model_instance.model.__class__.last_pred_diff = 0.0    # 记录上一次的预测误差

    # [新增]: 初始化跳过记录列表
    model_instance.model.__class__.skipped_steps_info = []
    
    if args.use_ret_steps:
        if '1.3B' in args.ckpt_dir:
            coeffs = [-5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02]
        elif '14B' in args.ckpt_dir:
            coeffs = [-3.03318725e+05, 4.90537029e+04, -2.65530556e+03, 5.87365115e+01, -3.15583525e-01]
        elif '480P' in args.ckpt_dir:
            coeffs = [ 2.57151496e+05, -3.54229917e+04,  1.40286849e+03, -1.35890334e+01, 1.32517977e-01]
        elif '720P' in args.ckpt_dir:
            coeffs = [ 8.10705460e+03,  2.13393892e+03, -3.72934672e+02,  1.66203073e+01, -4.17769401e-02]
        else:
            coeffs = [0]*5
        model_instance.model.__class__.coefficients = coeffs
        model_instance.model.__class__.ret_steps = 10
        model_instance.model.__class__.cutoff_steps = args.sample_steps * 2
    else:
        if '1.3B' in args.ckpt_dir:
            coeffs = [2.39676752e+03, -1.31110545e+03,  2.01331979e+02, -8.29855975e+00, 1.37887774e-01]
        elif '14B' in args.ckpt_dir:
            coeffs = [-5784.54975374,  5449.50911966, -1811.16591783,   256.27178429, -13.02252404]
        elif '480P' in args.ckpt_dir:
            coeffs = [-3.02331670e+02,  2.23948934e+02, -5.25463970e+01,  5.87348440e+00, -2.01973289e-01]
        elif '720P' in args.ckpt_dir:
            coeffs = [-114.36346466,   65.26524496,  -18.82220707,    4.91518089,   -0.23412683]
        else:
            coeffs = [0]*5
        model_instance.model.__class__.coefficients = coeffs
        model_instance.model.__class__.ret_steps = 2
        model_instance.model.__class__.cutoff_steps = args.sample_steps * 2 - 2

def generate(args):
    global_rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank
    _init_logging(global_rank)

    logging.info(f"Initialized process: Global Rank {global_rank}, Local Rank {local_rank}, World Size {world_size}")

    torch.cuda.set_device(local_rank)

    if args.ulysses_size > 1 or args.ring_size > 1:
        raise ValueError("Batch independent generation assumes ulysses_size=1 and ring_size=1.")

    if args.offload_model is None:
        args.offload_model = True 

    if dist.is_initialized():
        base_seed = [args.base_seed] if global_rank == 0 else [None]
        dist.broadcast_object_list(base_seed, src=0)
        args.base_seed = base_seed[0]

    # --- 读取 JSON 文件 ---
    json_data = []
    try:
        with open(args.prompt_json, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        logging.info(f"Loaded {len(json_data)} tasks from JSON.")
    except Exception as e:
        logging.error(f"Error reading JSON: {e}")
        sys.exit(1)

    cfg = WAN_CONFIGS[args.task]
    logging.info(f"Generation model config: {cfg}")

    # --- 实例化模型 ---
    is_i2v = "i2v" in args.task
    pipeline_kwargs = {
        "config": cfg,
        "checkpoint_dir": args.ckpt_dir,
        "device_id": device,
        "rank": 0, 
        "t5_fsdp": args.t5_fsdp,
        "dit_fsdp": args.dit_fsdp,
        "use_usp": False,
        "t5_cpu": args.t5_cpu,
    }

    if not is_i2v:
        pipeline = wan.WanT2V(**pipeline_kwargs)
        pipeline.__class__.generate = t2v_generate
    else:
        pipeline = wan.WanI2V(**pipeline_kwargs)
        pipeline.__class__.generate = i2v_generate

    setup_teacache(pipeline, args)

    prompt_expander = None
    if args.use_prompt_extend:
        if args.prompt_extend_method == "dashscope":
            prompt_expander = DashScopePromptExpander(model_name=args.prompt_extend_model, is_vl=is_i2v)
        elif args.prompt_extend_method == "local_qwen":
            prompt_expander = QwenPromptExpander(model_name=args.prompt_extend_model, is_vl=is_i2v, device=device)

    num_prompts = len(json_data)
    iterations_per_prompt = args.num_iterations
    total_jobs = num_prompts * iterations_per_prompt

    # --- 开始并发循环 ---
    # [新增] 在循环外生成统一的时间戳，保证这一次运行的所有任务写进同一个 CSV
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for job_idx in range(total_jobs):
        if job_idx % world_size != global_rank:
            continue

        prompt_idx = job_idx // iterations_per_prompt
        iter_idx = job_idx % iterations_per_prompt
        
        item = json_data[prompt_idx]
        current_prompt = item.get('prompt_en', item.get('prompt', args.prompt))
        current_image = item.get('image', args.image)
        
        clean_prompt = re.sub(r'[^\w\s-]', '', current_prompt)
        clean_prompt = clean_prompt.strip().replace(' ', '_')
        sanitized_prefix = clean_prompt[:60]
        suffix = '.png' if "t2i" in args.task else '.mp4'
        
        save_filename = f"{sanitized_prefix}-{iter_idx}{suffix}"
        save_path = os.path.join(args.output_dir, save_filename)

        if os.path.exists(save_path):
            logging.info(f"Skipping {save_filename}, file already exists.")
            continue

        logging.info(f"Generating [{prompt_idx}/{num_prompts}] (Iter {iter_idx}/{iterations_per_prompt}): {current_prompt[:40]}...")

        try:
            final_prompt = current_prompt
            img = None
            
            if is_i2v:
                if current_image is not None:
                    img = Image.open(current_image).convert("RGB")
                else:
                    raise ValueError(f"Task {args.task} requires an image, but none provided.")

            if args.use_prompt_extend and prompt_expander is not None:
                ext_out = prompt_expander(current_prompt, image=img, tar_lang=args.prompt_extend_target_lang, seed=args.base_seed)
                if ext_out.status:
                    final_prompt = ext_out.prompt

            # 重置所有动态缓存状态
            pipeline.model.cnt = 0
            pipeline.model.accumulated_rel_l1_distance_even = 0
            pipeline.model.accumulated_rel_l1_distance_odd = 0
            pipeline.model.previous_e0_even = None
            pipeline.model.previous_e0_odd = None
            pipeline.model.previous_residual_even = None
            pipeline.model.previous_residual_odd = None
            
            # =======================================================
            # [修改] 重置 ACI 分位数档位状态
            # =======================================================
            pipeline.model.current_quantile_level = args.init_q
            pipeline.model.last_pred_diff = 0.0

            # 清空上一轮的跳过记录
            pipeline.model.skipped_steps_info = []

            # 执行生成
            if not is_i2v:
                video = pipeline.generate(
                    final_prompt,
                    size=SIZE_CONFIGS[args.size], frame_num=args.frame_num,
                    shift=args.sample_shift, sample_solver=args.sample_solver,
                    sampling_steps=args.sample_steps, guide_scale=args.sample_guide_scale,
                    seed=args.base_seed, offload_model=args.offload_model
                )
            else:
                video = pipeline.generate(
                    final_prompt, img,  
                    max_area=MAX_AREA_CONFIGS[args.size], frame_num=args.frame_num,
                    shift=args.sample_shift, sample_solver=args.sample_solver,
                    sampling_steps=args.sample_steps, guide_scale=args.sample_guide_scale,
                    seed=args.base_seed, offload_model=args.offload_model
                )

            if video is None:
                continue

            # =======================================================
            # [新增] 1. 打印并记录跳过统计
            # =======================================================
            skipped_info = pipeline.model.skipped_steps_info
            total_passes = args.sample_steps * 2
            skip_rate = (len(skipped_info) / total_passes) * 100 if total_passes > 0 else 0
            
            logging.info(f"--- TeaCache Skip Report for Iter {iter_idx} ---")
            logging.info(f"Total Skipped Passes: {len(skipped_info)} / {total_passes} ({skip_rate:.1f}%)")
            logging.info(f"Skipped Details: {', '.join(skipped_info)}")
            logging.info(f"--------------------------------------------------")

            # [新增] 2. 追加保存至当前 GPU (Rank) 专属的 CSV 文件中
            csv_path = os.path.join(args.output_dir, f"teacache_skip_stats_rank_{global_rank}_{run_timestamp}.csv")
            file_exists = os.path.exists(csv_path)
            
            with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not file_exists:
                    # 如果文件不存在，先写个表头
                    writer.writerow(["Prompt", "Filename", "Total_Passes", "Skipped_Passes", "Skip_Rate", "Skipped_Details"])
                
                # 写入该视频的数据
                writer.writerow([
                    current_prompt, 
                    save_filename, 
                    total_passes, 
                    len(skipped_info), 
                    f"{skip_rate:.2f}%", 
                    ", ".join(skipped_info)
                ])
            # =======================================================

            if "t2i" in args.task:
                cache_image(
                    tensor=video.squeeze(1)[None], save_file=save_path,
                    nrow=1, normalize=True, value_range=(-1, 1))
            else:
                cache_video(
                    tensor=video[None], save_file=save_path, fps=cfg.sample_fps,
                    nrow=1, normalize=True, value_range=(-1, 1))

            logging.info(f"Successfully saved {save_path}")

        except Exception as e:
            logging.error(f"Error processing item {prompt_idx}: {e}")

    logging.info(f"Process {global_rank} finished its assigned tasks.")

if __name__ == "__main__":
    args = _parse_args()
    generate(args)