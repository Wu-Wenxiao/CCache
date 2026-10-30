"""Aggregate FLUX DiCache CP calibration CSV into per-step q_hat JSON files.

Input CSV schema (from cp_calibrate_flux.py):
    prompt_idx, step, delta_y, delta_residual, cp_score, prompt

FLUX is a single-stream model (one transformer forward per inference step), so
`step` runs 0..num_inference_steps-1 (no x2 split). The output `all_list` has
length T (NOT 2T as in WAN). No `cond` / `uncond` sub-dicts.

Per-step CP quantile (finite-sample conformal):
    q_level = min(ceil((n + 1) * (1 - alpha)) / n, 1.0)
    q_hat   = quantile(cp_scores, q_level, method='higher')

Outputs (filenames mirror WAN convention so downstream analysis scripts match):
  Per-alpha file:  stepwise_q_hat_{conf}_seed{seed}.json
      {"all_list": [q_step0, q_step1, ..., q_step_{T-1}]}
  Master file:     stepwise_q_hat_master_seed{seed}.json
      {"0.50": all_list, "0.55": all_list, ..., "0.95": all_list}

Notes:
  - `--clip_nonneg` clips negative cp_scores (predictor OVERESTIMATES true
    drift -- overly conservative, not a coverage concern) to 0 before taking
    the quantile. Matches the WAN nonnegative-score convention `max(0, gt - pred)`. Without
    it, q_hat can be slightly negative on some steps, which still works but
    complicates interpretation.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def cp_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal (1-alpha) quantile."""
    n = len(scores)
    if n == 0:
        return 0.0
    q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def build_stepwise_q_hat(df: pd.DataFrame, confidence: float, clip_nonneg: bool):
    """Return all_list (per-step q_hat, indexed by absolute step 0..T-1)."""
    alpha = 1.0 - confidence

    if clip_nonneg:
        df = df.copy()
        df["cp_score"] = df["cp_score"].clip(lower=0.0)

    max_step = int(df["step"].max())
    all_list = []
    for step in range(max_step + 1):
        scores = df[df["step"] == step]["cp_score"].values
        all_list.append(cp_quantile(scores, alpha))
    return all_list


def main(args):
    df = pd.read_csv(args.csv)
    if df.empty:
        raise SystemExit("empty CSV")

    n_total = len(df)
    n_prompts = df["prompt_idx"].nunique()
    max_step = int(df["step"].max())
    print(f"[agg] total rows={n_total}  unique prompts={n_prompts}  max step={max_step}")
    print(f"[agg] clip_nonneg={args.clip_nonneg}")

    os.makedirs(args.output_dir, exist_ok=True)
    seed_tag = f"_seed{args.seed}" if args.seed is not None else ""

    master = {}
    for conf in [float(c) for c in args.confidence_levels.split(",")]:
        all_list = build_stepwise_q_hat(df, conf, args.clip_nonneg)
        per_conf = {"all_list": all_list}
        out_path = os.path.join(args.output_dir, f"stepwise_q_hat_{conf:.2f}{seed_tag}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(per_conf, f, indent=2)
        nonzero = [v for v in all_list if v > 0]
        print(
            f"[agg] conf={conf:.2f}  "
            f"len={len(all_list)} nonzero={len(nonzero)} "
            f"max={max(nonzero) if nonzero else 0:.5f} "
            f"mean={(sum(all_list) / len(all_list)) if all_list else 0:.5f}"
        )
        master[f"{conf:.2f}"] = all_list

    master_path = os.path.join(args.output_dir, f"stepwise_q_hat_master{seed_tag}.json")
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"[agg] wrote master: {master_path}")

    # Sanity: monotonicity across alpha (higher confidence -> larger q_hat).
    keys = sorted(master.keys(), key=float)
    for i in range(len(keys) - 1):
        a, b = keys[i], keys[i + 1]
        diffs = [master[b][s] - master[a][s] for s in range(len(master[a]))]
        n_violations = sum(1 for d in diffs if d < -1e-9)
        if n_violations > 0:
            print(
                f"[agg][warn] {a} -> {b} not monotone at {n_violations} steps "
                f"(min diff = {min(diffs):+.5f}); usually a small-n artefact."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DiCache-CP calibration aggregator (FLUX, single-stream)")
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--seed", type=str, default=None, help="tag in output filename (matches base_seed)"
    )
    parser.add_argument(
        "--confidence_levels",
        type=str,
        default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95",
        help="comma-separated (1-alpha) levels",
    )
    parser.add_argument(
        "--clip_nonneg",
        action="store_true",
        help="clip negative cp_scores to 0 before taking the quantile",
    )
    args = parser.parse_args()
    main(args)
