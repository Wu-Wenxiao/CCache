"""CLI for the original TeaCache/Wan timestep quantile implementation.

Input must use signed cp_score and even_cond/odd_uncond flow labels.
The original quantile estimator is retained for experiment compatibility.
"""
import argparse
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('--output', required=True)
    parser.add_argument('--levels', default='0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95')
    args = parser.parse_args()
    levels = sorted(set(float(x) for x in args.levels.split(',')))
    if not levels or any(not 0 < x < 1 for x in levels):
        parser.error('Coverage levels must be in (0,1).')
    source = Path(__file__).resolve().parents[1]/'integrations/teacache/wan/q_hat_calibration_merge.py'
    spec = importlib.util.spec_from_file_location('wan_qhat', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Reject a wrong schema instead of silently producing a zero-valued bank.
    frame = module.pd.read_csv(args.csv)
    if not {'flow_type', 'step', 'cp_score'} <= set(frame.columns):
        parser.error('Expected flow_type, step and cp_score columns.')
    if frame.empty or not set(frame.flow_type) <= {'even_cond', 'odd_uncond'}:
        parser.error('Expected nonempty TeaCache/Wan calibration with even_cond/odd_uncond labels.')
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    bank = {}
    for level in levels:
        bank[f'{level:.2f}'] = module.generate_stepwise_q_hat(args.csv, str(target.with_name(f'{target.stem}_{level:.2f}.json')), level)
    target.write_text(json.dumps(bank, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
