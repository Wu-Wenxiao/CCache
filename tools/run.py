"""Portable launchers for CCache on TeaCache and DiCache (FLUX/Wan).

Use --dry-run to inspect commands without importing model dependencies.
Extra arguments following -- are forwarded to the original implementation.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('integration', choices=['teacache-wan', 'teacache-flux', 'dicache-wan', 'dicache-flux'])
    parser.add_argument('action', choices=['calibrate', 'build', 'infer', 'baseline', 'static'])
    parser.add_argument('--prompts', default=os.getenv('PROMPT_JSON'))
    parser.add_argument('--checkpoint', default=os.getenv('CKPT_DIR'))
    parser.add_argument('--wan-root', default=os.getenv('WAN_ROOT'))
    parser.add_argument('--model-id', default=os.getenv('MODEL_ID', 'black-forest-labs/FLUX.1-dev'))
    parser.add_argument('--output', default=os.getenv('OUTPUT_DIR'))
    parser.add_argument('--qhat', default=os.getenv('QHAT_JSON'))
    parser.add_argument('--csv', default=os.getenv('CALIBRATION_CSV'))
    parser.add_argument('--workers', type=int, default=int(os.getenv('GPUS_PER_NODE', '1')))
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--seed', type=int, default=int(os.getenv('SEED', '42')))
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--init-q', type=float, default=None)
    parser.add_argument('--cp-level', default='0.90')
    parser.add_argument('--task', default=os.getenv('TASK'))
    parser.add_argument('--size', default=os.getenv('SIZE', '832*480'))
    parser.add_argument('--skip-save', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    argv = sys.argv[1:]
    separator = argv.index('--') if '--' in argv else len(argv)
    args = parser.parse_args(argv[:separator])
    extra = argv[separator+1:]
    if args.workers < 1:
        parser.error('--workers must be positive')
    method, family = args.integration.split('-')
    dicache_flux = args.integration == 'dicache-flux'
    if args.action in {'baseline', 'static'} and not dicache_flux:
        parser.error('The baseline/static launcher actions currently support dicache-flux only.')
    output = Path(args.output or ROOT/'outputs'/args.integration/args.action).expanduser().resolve()
    default_steps = '30' if dicache_flux else ('28' if family == 'flux' else '50')
    steps = args.steps or int(os.getenv('SAMPLE_STEPS', default_steps))
    default_threshold = ('0.4' if dicache_flux else '0.08') if method == 'dicache' else ('0.6' if family == 'flux' else '0.2')
    threshold = args.threshold if args.threshold is not None else float(os.getenv('THRESHOLD', default_threshold))
    init_q = args.init_q if args.init_q is not None else float(os.getenv('INIT_Q', '0.80' if dicache_flux else '0.95'))
    task = args.task or ('flux-dev' if family == 'flux' else 't2v-1.3B')
    model_id = args.model_id
    if Path(model_id).expanduser().exists() or model_id.startswith(('/', './', '../', '~')):
        model_id = str(Path(model_id).expanduser().resolve())
    env = os.environ.copy()
    py = sys.executable
    distributed = [py, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', f'--nproc-per-node={args.workers}']
    folder = ROOT/'integrations'/method/family

    def required(value, flag):
        if not value:
            parser.error(f'{flag} is required for {args.integration} {args.action}')
        return str(Path(value).expanduser().resolve())

    if args.skip_save and not (args.integration == 'teacache-flux' and args.action == 'calibrate'):
        parser.error('--skip-save is supported only for TeaCache FLUX calibration.')
    if args.action == 'build':
        csv = required(args.csv, '--csv')
        if dicache_flux:
            cmd = [py, str(folder/'cp_aggregate_flux.py'), '--csv', csv, '--output_dir', str(output), '--seed', str(args.seed)]
        elif method == 'teacache' and family == 'wan':
            qhat = Path(args.qhat or output/'qhat.json').expanduser().resolve()
            cmd = [py, str(ROOT/'tools/build_wan_qhat.py'), csv, '--output', str(qhat)]
        else:
            parser.error('This integration exports its quantile bank during calibration; see README.')
    else:
        prompts = required(args.prompts, '--prompts')
        if not args.dry_run and not Path(prompts).is_file():
            parser.error(f'Prompt JSON does not exist: {prompts}')
        if dicache_flux:
            common = ['--task', task, '--ckpt_dir', model_id, '--num_inference_steps', str(steps), '--base_seed', str(args.seed), '--output_dir', str(output)]
            if args.action == 'calibrate':
                cmd = [py, str(folder/'cp_calibrate_flux.py'), *common, '--prompt_file', prompts]
            else:
                name = 'p_dicache_generate_flux_aci.py' if args.action == 'infer' else 'p_dicache_generate_flux.py'
                cmd = distributed + [str(folder/name), *common, '--prompt_json', prompts, '--rel_l1_thresh', str(threshold)]
        elif family == 'flux':
            cmd = [py, str(folder/'p_teacache_flux_v4_cal_aci.py'), '--input_json', prompts, '--output_dir', str(output), '--model_id', model_id, '--num_inference_steps', str(steps), '--seed', str(args.seed), '--rel_l1_thresh', str(threshold)]
            if args.action == 'calibrate':
                cmd += ['--calibration', '--calibration_output_prefix', 'calibration']
                if args.skip_save:
                    cmd += ['--calibration_skip_image_save']
        else:
            wan_root = required(args.wan_root, '--wan-root')
            checkpoint = required(args.checkpoint, '--checkpoint')
            if not args.dry_run:
                if not (Path(wan_root)/'wan').is_dir():
                    parser.error('--wan-root must contain the upstream wan package.')
                if not Path(checkpoint).is_dir():
                    parser.error('--checkpoint must be a local model directory.')
            env['PYTHONPATH'] = wan_root + os.pathsep + env.get('PYTHONPATH', '')
            common = ['--task', task, '--size', args.size, '--ckpt_dir', checkpoint, '--sample_steps', str(steps), '--base_seed', str(args.seed)]
            if args.action == 'calibrate':
                name = 'p_teacache_generate_cal.py' if method == 'teacache' else 'p_run_wan_dicache_cal.py'
                cmd = [py, str(folder/name), *common, '--prompt_file', prompts]
            elif method == 'teacache':
                cmd = distributed + [str(folder/'p_teacache_generate_stepwise_same_aci_v4.py'), *common, '--prompt_json', prompts, '--output_dir', str(output), '--teacache_thresh', str(threshold)]
            else:
                cmd = distributed + [str(folder/'p_run_wan_dicache_aci_both.py'), *common, '--prompt_file', prompts, '--out_dir', str(output), '--rel_l1_thresh', str(threshold)]
        if args.action in {'infer', 'static'}:
            qhat = required(args.qhat, '--qhat')
            if not args.dry_run and not Path(qhat).is_file():
                parser.error(f'Quantile bank does not exist: {qhat}')
            cmd += ['--q_hat_json', str(qhat)]
            if args.action == 'static':
                cmd += ['--cp_alpha_key', str(args.cp_level)]
            else:
                cmd += ['--aci_init_quantile_level' if dicache_flux else '--init_q', str(init_q)]
    cmd += extra
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if args.action == 'calibrate' and output.exists() and any(output.iterdir()):
        parser.error('Use a fresh --output directory for calibration to avoid mixing old temporary records.')
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, cwd=output, env=env, check=True)


if __name__ == '__main__':
    main()
