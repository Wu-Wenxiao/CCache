# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Parallel version of teacache_generate_cal.py
# Each GPU independently handles a disjoint subset of prompts.
# Noise init logic is identical to the original: all prompts use args.base_seed,
# so every prompt sees the same initial noise (by design, to isolate prompt differences).

import argparse
from datetime import datetime
import logging
import os
import sys
import warnings
import json
import csv

warnings.filterwarnings('ignore')

import torch
import torch.multiprocessing as mp
import random
from contextlib import contextmanager
import torch.cuda.amp as amp
import numpy as np
import math
from tqdm import tqdm

import wan
from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES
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
# 生成函数 (与原版完全一致，保留 seed/noise 逻辑)
# ===========================================================
def t2v_generate(
    self, input_prompt,
    size=(1280, 720), frame_num=81, shift=5.0,
    sample_solver='unipc', sampling_steps=50,
    guide_scale=5.0, n_prompt="", seed=-1, offload_model=True,
):
    F = frame_num
    target_shape = (
        self.vae.model.z_dim,
        (F - 1) // self.vae_stride[0] + 1,
        size[1] // self.vae_stride[1],
        size[0] // self.vae_stride[2],
    )
    seq_len = (
        math.ceil(
            (target_shape[2] * target_shape[3])
            / (self.patch_size[1] * self.patch_size[2])
            * target_shape[1] / self.sp_size
        ) * self.sp_size
    )

    if n_prompt == "":
        n_prompt = self.sample_neg_prompt
    # ---- seed/noise 逻辑与原版完全相同 ----
    seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
    seed_g = torch.Generator(device=self.device)
    seed_g.manual_seed(seed)

    if not self.t5_cpu:
        self.text_encoder.model.to(self.device)
        context = self.text_encoder([input_prompt], self.device)
        context_null = self.text_encoder([n_prompt], self.device)
        if offload_model:
            self.text_encoder.model.cpu()
            torch.cuda.empty_cache()  # <--- 新增：必须强制清空缓存，否则 10GB 显存依然被霸占
    else:
        context = self.text_encoder([input_prompt], torch.device('cpu'))
        context_null = self.text_encoder([n_prompt], torch.device('cpu'))
        context = [t.to(self.device) for t in context]
        context_null = [t.to(self.device) for t in context_null]

    noise = [
        torch.randn(
            target_shape[0], target_shape[1], target_shape[2], target_shape[3],
            dtype=torch.float32, device=self.device, generator=seed_g,
        )
    ]

    @contextmanager
    def noop_no_sync(): yield
    no_sync = getattr(self.model, 'no_sync', noop_no_sync)

    with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():
        if sample_solver == 'unipc':
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)
            sample_scheduler.set_timesteps(sampling_steps, device=self.device, shift=shift)
            timesteps = sample_scheduler.timesteps
        elif sample_solver == 'dpm++':
            sample_scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
            timesteps, _ = retrieve_timesteps(
                sample_scheduler, device=self.device, sigmas=sampling_sigmas)
        else:
            raise NotImplementedError("Unsupported solver.")

        latents = noise
        arg_c    = {'context': context,      'seq_len': seq_len}
        arg_null = {'context': context_null, 'seq_len': seq_len}

        # ---- 修复点 2：在进入循环前，务必将模型搬回 GPU ----
        if offload_model:
            self.model.to(self.device)

        for _, t in enumerate(tqdm(timesteps, desc=f"[GPU{self.device}]", leave=False)):
            latent_model_input = latents
            timestep = torch.stack([t])

            noise_pred_cond   = self.model(latent_model_input, t=timestep, **arg_c)[0]
            noise_pred_uncond = self.model(latent_model_input, t=timestep, **arg_null)[0]
            noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)

            temp_x0 = sample_scheduler.step(
                noise_pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                return_dict=False, generator=seed_g,
            )[0]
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

# ===========================================================
# CP 数据收集探针 (与原版逻辑完全一致)
# ===========================================================
def teacache_forward_calibration(
    self, x, t, context, seq_len, clip_fea=None, y=None,
):
    if self.model_type == 'i2v':
        assert clip_fea is not None and y is not None
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)
    if y is not None:
        x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

    x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    x = torch.cat([
        torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1) for u in x
    ])

    with amp.autocast(dtype=torch.float32):
        e  = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))

    context_lens = None
    context = self.text_embedding(torch.stack([
        torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context
    ]))
    if clip_fea is not None:
        context_clip = self.img_emb(clip_fea)
        context = torch.concat([context_clip, context], dim=1)

    kwargs = dict(
        e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes,
        freqs=self.freqs, context=context, context_lens=context_lens,
    )

    if self.enable_teacache:
        modulated_inp = e0 if self.use_ref_steps else e

        if self.cnt % 2 == 0:  # even -> condition
            self.is_even = True
            if self.previous_e0_even is not None:
                input_diff = (
                    (modulated_inp - self.previous_e0_even).abs().mean()
                    / self.previous_e0_even.abs().mean()
                ).cpu().item()
            else:
                input_diff = 0.0
            self.previous_e0_even = modulated_inp.clone()

            ori_x = x.clone()
            for block in self.blocks:
                x = block(x, **kwargs)
            current_residual = x - ori_x

            if (
                self.previous_residual_even is not None
                and self.cnt >= self.ret_steps
                and self.cnt < self.cutoff_steps
            ):
                gt_diff = (
                    (current_residual - self.previous_residual_even).abs().mean()
                    / self.previous_residual_even.abs().mean()
                ).cpu().item()
                rescale_func = np.poly1d(self.coefficients)
                pred_diff  = rescale_func(input_diff)
                cp_score   = max(0.0, gt_diff - pred_diff)
                self.calibration_data.append({
                    "prompt_idx": getattr(self, "current_prompt_idx", 0),
                    "step":       self.cnt,
                    "flow_type":  "even_cond",
                    "input_diff": input_diff,
                    "pred_diff":  pred_diff,
                    "gt_diff":    gt_diff,
                    "cp_score":   cp_score,
                    "prompt":     getattr(self, "current_prompt", ""),
                })
            self.previous_residual_even = current_residual

        else:  # odd -> uncondition
            self.is_even = False
            if self.previous_e0_odd is not None:
                input_diff = (
                    (modulated_inp - self.previous_e0_odd).abs().mean()
                    / self.previous_e0_odd.abs().mean()
                ).cpu().item()
            else:
                input_diff = 0.0
            self.previous_e0_odd = modulated_inp.clone()

            ori_x = x.clone()
            for block in self.blocks:
                x = block(x, **kwargs)
            current_residual = x - ori_x

            if (
                self.previous_residual_odd is not None
                and self.cnt >= self.ret_steps
                and self.cnt < self.cutoff_steps
            ):
                gt_diff = (
                    (current_residual - self.previous_residual_odd).abs().mean()
                    / self.previous_residual_odd.abs().mean()
                ).cpu().item()
                rescale_func = np.poly1d(self.coefficients)
                pred_diff  = rescale_func(input_diff)
                cp_score   = max(0.0, gt_diff - pred_diff)
                self.calibration_data.append({
                    "prompt_idx": getattr(self, "current_prompt_idx", 0),
                    "step":       self.cnt,
                    "flow_type":  "odd_uncond",
                    "input_diff": input_diff,
                    "pred_diff":  pred_diff,
                    "gt_diff":    gt_diff,
                    "cp_score":   cp_score,
                    "prompt":     getattr(self, "current_prompt", ""),
                })
            self.previous_residual_odd = current_residual

    else:
        for block in self.blocks:
            x = block(x, **kwargs)

    x = self.head(x, e)
    x = self.unpatchify(x, grid_sizes)
    self.cnt += 1
    if self.cnt >= self.num_steps:
        self.cnt = 0
    return [u.float() for u in x]

# ===========================================================
# 每个 GPU 进程的 worker 函数
# ===========================================================
def worker(
    rank: int,
    world_size: int,
    args,
    prompts_list: list,
    # result_queue,          # mp.Queue，收集各进程的 calibration_data
):
    """在单张 GPU 上独立跑分配到的 prompts，完成后把数据放入 result_queue。"""
    import gc
    import torch.distributed as dist

    device = rank  # local_rank == rank（单机多卡场景）
    torch.cuda.set_device(device)

    # 日志只在 rank-0 输出 INFO
    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s][rank0] %(levelname)s: %(message)s",
            handlers=[logging.StreamHandler(sys.stdout)],
        )
    else:
        logging.basicConfig(level=logging.ERROR)

    # 可选：初始化 NCCL（若需要跨 GPU 集合通信；标定时通常不需要）
    if world_size > 1 and args.use_nccl:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
        )

    # ---- 将 prompt 列表按 rank 分片 ----
    local_prompts = [p for i, p in enumerate(prompts_list) if i % world_size == rank]
    # 保留全局索引，保证 prompt_idx 与原版一致
    local_indices = [i for i in range(len(prompts_list)) if i % world_size == rank]

    logging.info(
        f"[rank={rank}] Assigned {len(local_prompts)} / {len(prompts_list)} prompts: "
        f"indices {local_indices}"
    )

    cfg = WAN_CONFIGS[args.task]

    # ---- 初始化 Pipeline（每个进程独立加载，互不干扰）----
    wan_t2v = wan.WanT2V(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        device_id=device,
        rank=rank if (world_size > 1 and args.use_nccl) else 0,
        t5_fsdp=args.t5_fsdp,
        dit_fsdp=args.dit_fsdp,
        use_usp=False,  # 并行模式下每卡独立推理，不使用 USP
        t5_cpu=args.t5_cpu,
    )

    # ---- 挂载探针 ----
    wan_t2v.__class__.generate = t2v_generate
    wan_t2v.model.__class__.enable_teacache    = True
    wan_t2v.model.__class__.forward            = teacache_forward_calibration
    wan_t2v.model.__class__.num_steps          = args.sample_steps * 2
    wan_t2v.model.__class__.teacache_thresh    = -1e6   # 强制计算每一步
    wan_t2v.model.__class__.use_ref_steps      = args.use_ret_steps
    wan_t2v.model.__class__.calibration_data   = []    # 每个进程独立列表

    # ---- 多项式系数 & 窗口参数 ----
    if args.use_ret_steps:
        if '1.3B' in args.ckpt_dir:
            wan_t2v.model.__class__.coefficients = [
                -5.21862437e+04, 9.23041404e+03, -5.28275948e+02,
                1.36987616e+01, -4.99875664e-02]
        if '14B' in args.ckpt_dir:
            wan_t2v.model.__class__.coefficients = [
                -3.03318725e+05, 4.90537029e+04, -2.65530556e+03,
                5.87365115e+01, -3.15583525e-01]
        wan_t2v.model.__class__.ret_steps     = 5 * 2
        wan_t2v.model.__class__.cutoff_steps  = args.sample_steps * 2
    else:
        if '1.3B' in args.ckpt_dir:
            wan_t2v.model.__class__.coefficients = [
                2.39676752e+03, -1.31110545e+03, 2.01331979e+02,
                -8.29855975e+00, 1.37887774e-01]
        if '14B' in args.ckpt_dir:
            wan_t2v.model.__class__.coefficients = [
                -5784.54975374, 5449.50911966, -1811.16591783,
                256.27178429, -13.02252404]
        wan_t2v.model.__class__.ret_steps     = 0
        wan_t2v.model.__class__.cutoff_steps  = args.sample_steps * 2

    # ---- 逐 prompt 标定 ----
    for local_i, (p_idx, current_prompt) in enumerate(zip(local_indices, local_prompts)):
        logging.info(
            f"[rank={rank}] [{local_i+1}/{len(local_prompts)}] "
            f"Global idx={p_idx}: {current_prompt[:60]}"
        )

        # 状态重置（instance attribute，不污染其他进程）
        wan_t2v.model.current_prompt_idx      = p_idx
        wan_t2v.model.cnt                     = 0
        wan_t2v.model.previous_e0_even        = None
        wan_t2v.model.previous_e0_odd         = None
        wan_t2v.model.previous_residual_even  = None
        wan_t2v.model.previous_residual_odd   = None
        wan_t2v.model.current_prompt          = current_prompt

        # 生成（seed 与原版完全一致：固定 args.base_seed，所有 prompt 同一初始 noise）
        _ = wan_t2v.generate(
            current_prompt,
            size=SIZE_CONFIGS[args.size],
            frame_num=args.frame_num,
            shift=args.sample_shift,
            sample_solver=args.sample_solver,
            sampling_steps=args.sample_steps,
            guide_scale=args.sample_guide_scale,
            # seed=args.base_seed,          # <-- 固定种子，与原版一致
            seed=args.base_seed if args.base_seed == -1 else args.base_seed + p_idx,
            offload_model=args.offload_model,
        )

    # ---- 将本进程收集到的数据推送到队列 ----
    # result_queue.put(wan_t2v.model.__class__.calibration_data)
    # logging.info(f"[rank={rank}] Done. Collected {len(wan_t2v.model.__class__.calibration_data)} records.")
    # 修改后：
    import json

    local_data = wan_t2v.model.__class__.calibration_data
    tmp_file = f"seed{args.base_seed}_tmp_cal_data_rank{rank}.json"
    with open(tmp_file, 'w', encoding='utf-8') as f:
        json.dump(local_data, f)
    logging.info(f"[rank={rank}] Done. Saved {len(local_data)} records to {tmp_file}.")

    if world_size > 1 and args.use_nccl and dist.is_initialized():
        dist.destroy_process_group()

# ===========================================================
# 汇总、计算分位数、保存 CSV
# ===========================================================
def calculate_q_hat(scores_array, alpha):
    n = len(scores_array)
    if n == 0:
        return 0.0
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores_array, q_level, method='higher')


def aggregate_and_report(all_data: list, args):
    """合并所有进程的数据，保存 CSV，打印 q_hat。"""
    # csv_file = "cp_calibration_results.csv"
    csv_file = f"{args.task}_seed{args.base_seed}_cp_calibration_results.csv"
    fieldnames = ["prompt_idx", "step", "flow_type",
                  "input_diff", "pred_diff", "gt_diff", "cp_score", "prompt"]
    with open(csv_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_data)
    logging.info(f"Saved {len(all_data)} records to {csv_file}")

    scores_cond   = np.array([d['cp_score'] for d in all_data if d.get('flow_type') == 'even_cond'])
    scores_uncond = np.array([d['cp_score'] for d in all_data if d.get('flow_type') == 'odd_uncond'])

    logging.info("\n" + "="*60)
    logging.info(" Conformal Prediction Calibration Results")
    logging.info("="*60)

    if len(scores_cond) > 0:
        logging.info(f" [Condition Flow (Even)] Total Points: {len(scores_cond)}")
        logging.info(f"   Max Error : {np.max(scores_cond):.6f}")
        logging.info(f"   Mean Error: {np.mean(scores_cond):.6f}")
        logging.info(f"   -> q_hat (90% Conf): {calculate_q_hat(scores_cond, 0.10):.6f}")
        logging.info(f"   -> q_hat (95% Conf): {calculate_q_hat(scores_cond, 0.05):.6f}")
    else:
        logging.warning(" [Condition Flow] No data collected.")

    logging.info("-" * 60)

    if len(scores_uncond) > 0:
        logging.info(f" [Uncondition Flow (Odd)] Total Points: {len(scores_uncond)}")
        logging.info(f"   Max Error : {np.max(scores_uncond):.6f}")
        logging.info(f"   Mean Error: {np.mean(scores_uncond):.6f}")
        logging.info(f"   -> q_hat (90% Conf): {calculate_q_hat(scores_uncond, 0.10):.6f}")
        logging.info(f"   -> q_hat (95% Conf): {calculate_q_hat(scores_uncond, 0.05):.6f}")
    else:
        logging.warning(" [Uncondition Flow] No data collected.")

    logging.info("="*60 + "\n")


# ===========================================================
# 主入口
# ===========================================================
def generate(args):
    # logging for main process
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # 读取 prompt 列表
    prompts_list = []
    if args.prompt_file and os.path.exists(args.prompt_file):
        with open(args.prompt_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in data:
                prompts_list.append(item["prompt"] if isinstance(item, dict) else item)
    else:
        prompts_list.append(
            args.prompt if args.prompt else EXAMPLE_PROMPT[args.task]["prompt"]
        )

    logging.info(f"Loaded {len(prompts_list)} prompts.")

    # 自动检测可用 GPU 数量
    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise RuntimeError("No CUDA devices found.")
    world_size = min(world_size, len(prompts_list))  # 不超过 prompt 数量
    logging.info(f"Launching {world_size} parallel GPU workers.")

    # 使用 mp.Queue 收集各进程结果
    # result_queue = mp.Queue()

    # mp.spawn(
    #     worker,
    #     args=(world_size, args, prompts_list, result_queue),
    #     nprocs=world_size,
    #     join=True,
    # )

    # # 汇总所有进程的数据（顺序按 prompt_idx 排列）
    # all_data = []
    # while not result_queue.empty():
    #     all_data.extend(result_queue.get())


    # 修改后：
    # 1. 正常拉起子进程（不再传递 queue）
    mp.spawn(
        worker,
        args=(world_size, args, prompts_list), # 注意这里删掉了 result_queue
        nprocs=world_size,
        join=True,
    )

    # 2. 子进程全部安全结束后，主进程读取所有临时文件并合并
    import glob

    all_data = []
    tmp_files = glob.glob(f"seed{args.base_seed}_tmp_cal_data_rank*.json")

    for tmp_file in tmp_files:
        with open(tmp_file, 'r', encoding='utf-8') as f:
            all_data.extend(json.load(f))
        os.remove(tmp_file) # 读取完毕后顺手删掉临时垃圾文件

    all_data.sort(key=lambda d: (d['prompt_idx'], d['step']))

    aggregate_and_report(all_data, args)


def _validate_args(args):
    assert args.ckpt_dir is not None, "Please specify the checkpoint directory."
    if args.sample_steps is None:
        args.sample_steps = 40 if "i2v" in args.task else 50
    if args.sample_shift is None:
        args.sample_shift = (
            3.0 if "i2v" in args.task and args.size in ["832*480", "480*832"] else 5.0
        )
    if args.frame_num is None:
        args.frame_num = 1 if "t2i" in args.task else 81
    # args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(0, sys.maxsize)
    args.base_seed = args.base_seed if args.base_seed >= 0 else -1


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Parallel Conformal Prediction Calibration for TeaCache"
    )
    parser.add_argument("--prompt_file", type=str, default="prompt.json")
    parser.add_argument("--task", type=str, default="t2v-14B", choices=list(WAN_CONFIGS.keys()))
    parser.add_argument("--size", type=str, default="1280*720", choices=list(SIZE_CONFIGS.keys()))
    parser.add_argument("--frame_num", type=int, default=None)
    parser.add_argument("--ckpt_dir", type=str, default=None)
    parser.add_argument("--offload_model", type=str2bool, default=None)
    parser.add_argument("--t5_fsdp", action="store_true", default=False)
    parser.add_argument("--t5_cpu", action="store_true", default=False)
    parser.add_argument("--dit_fsdp", action="store_true", default=False)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--base_seed", type=int, default=42,
                        help="Fixed seed for noise init. All prompts use the same noise.")
    parser.add_argument("--sample_solver", type=str, default='unipc', choices=['unipc', 'dpm++'])
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--sample_shift", type=float, default=None)
    parser.add_argument("--sample_guide_scale", type=float, default=5.0)
    parser.add_argument("--use_ret_steps", action="store_true", default=False)
    parser.add_argument("--use_nccl", action="store_true", default=False,
                        help="Init NCCL process group inside each worker (normally not needed).")
    args = parser.parse_args()
    _validate_args(args)
    return args


if __name__ == "__main__":
    # mp.spawn 在 Windows/macOS 需要 spawn context；Linux fork 也可用
    mp.set_start_method('spawn', force=True)
    args = _parse_args()
    # 标定模式强制阈值为极小值（让每步都真实计算）
    args.teacache_thresh = -1e6
    # if args.offload_model is None:
    #     args.offload_model = True  # 单卡负担较重时建议 offload
    generate(args)



