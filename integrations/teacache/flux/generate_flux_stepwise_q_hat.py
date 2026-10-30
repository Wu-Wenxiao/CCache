#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate step-wise q_hat JSON for FLUX TeaCache calibration CSV.

This is adapted from the WAN even/odd flow script, but for the FLUX CSV we just produced:
  - flow_type is usually "flux_single"
  - step starts at 1 because step 0 has no previous residual
  - output all_list[0] is filled with 0.0
  - all_list[k] stores the q_hat for calibration step k

Expected FLUX calibration columns include:
  step, flow_type, cp_score, underestimate_cp_score, signed_error, l1_loss, ...

Recommended usage:
  # Use signed conformal score: q_hat = quantile(gt_diff - pred_diff)
  python generate_flux_stepwise_q_hat.py flux_seed42_calibration_results_cleaned.csv

  # Use non-negative underestimate-only score:
  python generate_flux_stepwise_q_hat.py flux_seed42_calibration_results_cleaned.csv \
    --score_col underestimate_cp_score

  # Write outputs to a specific directory:
  python generate_flux_stepwise_q_hat.py flux_seed42_calibration_results_cleaned.csv \
    --output_dir ./q_hat_flux

Outputs:
  <output_dir>/flux_stepwise_q_hat_<conf>.json
  <output_dir>/flux_stepwise_q_hat_master.json
  <output_dir>/flux_stepwise_q_hat_summary.csv

The master JSON format is directly suitable for dynamic confidence lookup:
  {
    "0.50": [q0, q1, q2, ...],
    "0.55": [q0, q1, q2, ...],
    ...
    "0.95": [q0, q1, q2, ...]
  }
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


DEFAULT_CONFIDENCE_LEVELS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


def parse_confidence_levels(s: str) -> list[float]:
    vals = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        v = float(part)
        if not (0.0 < v < 1.0):
            raise ValueError(f"confidence level must be in (0, 1), got {v}")
        vals.append(v)
    if not vals:
        raise ValueError("No valid confidence levels provided.")
    return vals


def calculate_cp_quantile(scores: np.ndarray, confidence_level: float) -> float:
    """
    Conformal finite-sample quantile:
        q_level = ceil((n + 1) * confidence_level) / n
    capped at 1.0, using method='higher'.
    """
    scores = np.asarray(scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]

    n = len(scores)
    if n == 0:
        return 0.0

    q_level = min(math.ceil((n + 1) * confidence_level) / n, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def load_flux_calibration_csv(
    csv_path: str,
    score_col: str,
    flow_type: Optional[str],
) -> pd.DataFrame:
    """
    Read calibration CSV robustly.
    pandas.read_csv can correctly parse quoted multiline prompt fields.
    """
    df = pd.read_csv(csv_path)

    required = {"step", score_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {list(df.columns)}"
        )

    if flow_type is not None and "flow_type" in df.columns:
        before = len(df)
        df = df[df["flow_type"].astype(str) == flow_type].copy()
        after = len(df)
        print(f"[INFO] Filter flow_type == {flow_type!r}: {after}/{before} rows kept.")
    elif flow_type is not None and "flow_type" not in df.columns:
        print("[WARN] --flow_type was set, but CSV has no flow_type column; no filtering applied.")

    df["step"] = pd.to_numeric(df["step"], errors="coerce")
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")

    df = df.dropna(subset=["step", score_col]).copy()
    df["step"] = df["step"].astype(int)

    return df


def generate_stepwise_q_hat(
    df: pd.DataFrame,
    confidence_level: float,
    score_col: str,
    num_inference_steps: Optional[int] = None,
    clip_nonnegative: bool = False,
) -> tuple[list[float], dict[str, float], list[dict]]:
    """
    Returns:
      all_list:
        q_hat list indexed by FLUX transformer forward step.
        If calibration has steps 1..27 and num_inference_steps=28,
        all_list length is 28 and all_list[0] = 0.0.

      q_hat_by_step:
        dict keyed by string step.

      summary_rows:
        rows useful for debug/inspection CSV.
    """
    if df.empty:
        max_step = (num_inference_steps - 1) if num_inference_steps else 0
    else:
        observed_max_step = int(df["step"].max())
        if num_inference_steps is None:
            max_step = observed_max_step
        else:
            max_step = num_inference_steps - 1
            if observed_max_step > max_step:
                print(
                    f"[WARN] CSV max step {observed_max_step} > num_inference_steps-1 {max_step}; "
                    f"using CSV max step."
                )
                max_step = observed_max_step

    q_hat_by_step: dict[str, float] = {}
    all_list: list[float] = []
    summary_rows: list[dict] = []

    for step in range(max_step + 1):
        scores = df.loc[df["step"] == step, score_col].to_numpy(dtype=np.float64)

        if clip_nonnegative:
            scores = np.maximum(scores, 0.0)

        q_hat = calculate_cp_quantile(scores, confidence_level)
        if clip_nonnegative:
            q_hat = max(0.0, q_hat)

        q_hat_by_step[str(step)] = q_hat
        all_list.append(q_hat)

        finite_scores = scores[np.isfinite(scores)]
        summary_rows.append({
            "confidence_level": f"{confidence_level:.2f}",
            "step": step,
            "n": int(len(finite_scores)),
            "q_hat": q_hat,
            "score_min": float(np.min(finite_scores)) if len(finite_scores) else "",
            "score_mean": float(np.mean(finite_scores)) if len(finite_scores) else "",
            "score_max": float(np.max(finite_scores)) if len(finite_scores) else "",
        })

    return all_list, q_hat_by_step, summary_rows


def save_json(path: str | Path, payload) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)


def write_summary_csv(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate FLUX step-wise q_hat JSON from calibration CSV."
    )
    parser.add_argument("csv_path", help="Path to cleaned or raw FLUX calibration CSV.")
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory. Default: same directory as csv_path.",
    )
    parser.add_argument(
        "--output_prefix",
        default="flux_stepwise_q_hat",
        help="Output prefix. Default: flux_stepwise_q_hat",
    )
    parser.add_argument(
        "--confidence_levels",
        default=",".join(f"{x:.2f}" for x in DEFAULT_CONFIDENCE_LEVELS),
        help="Comma-separated levels, e.g. 0.50,0.55,...,0.95",
    )
    parser.add_argument(
        "--score_col",
        default="cp_score",
        help=(
            "Score column to calibrate. "
            "Use cp_score for signed error gt_diff-pred_diff. "
            "Use underestimate_cp_score for non-negative safety margin."
        ),
    )
    parser.add_argument(
        "--flow_type",
        default="flux_single",
        help="Filter by flow_type. Default: flux_single. Use --flow_type '' to disable.",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=None,
        help=(
            "Optional total denoising steps. If 28, output list length is 28. "
            "If omitted, infer from max CSV step + 1."
        ),
    )
    parser.add_argument(
        "--clip_nonnegative",
        action="store_true",
        help="Clamp scores and q_hat to >= 0. Useful when q_hat is used only as safety margin.",
    )

    args = parser.parse_args()

    flow_type = args.flow_type
    if flow_type is not None and str(flow_type).strip() == "":
        flow_type = None

    confidence_levels = parse_confidence_levels(args.confidence_levels)

    csv_path = Path(args.csv_path)
    output_dir = Path(args.output_dir) if args.output_dir else csv_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading CSV: {csv_path}")
    df = load_flux_calibration_csv(
        csv_path=str(csv_path),
        score_col=args.score_col,
        flow_type=flow_type,
    )

    if df.empty:
        print("[WARN] No usable rows found after filtering and numeric conversion.")

    print(f"[INFO] Rows used: {len(df)}")
    if len(df):
        print(f"[INFO] Step range: {int(df['step'].min())}..{int(df['step'].max())}")
        print(f"[INFO] Score column: {args.score_col}")
        print(f"[INFO] Score range: {df[args.score_col].min():.6f}..{df[args.score_col].max():.6f}")

    master_dict: dict[str, list[float]] = {}
    all_summary_rows: list[dict] = []

    for conf in confidence_levels:
        key = f"{conf:.2f}"
        all_list, q_hat_by_step, summary_rows = generate_stepwise_q_hat(
            df=df,
            confidence_level=conf,
            score_col=args.score_col,
            num_inference_steps=args.num_inference_steps,
            clip_nonnegative=args.clip_nonnegative,
        )

        master_dict[key] = all_list
        all_summary_rows.extend(summary_rows)

        per_level_payload = {
            "metadata": {
                "source_csv": str(csv_path),
                "score_col": args.score_col,
                "flow_type": flow_type,
                "confidence_level": conf,
                "num_rows": int(len(df)),
                "num_steps_in_list": len(all_list),
                "clip_nonnegative": bool(args.clip_nonnegative),
                "note": "all_list[k] is q_hat for FLUX step k; step 0 is usually 0 because calibration starts at step 1.",
            },
            "flux_single": q_hat_by_step,
            "all_list": all_list,
        }

        out_json = output_dir / f"{args.output_prefix}_{key}.json"
        save_json(out_json, per_level_payload)

        nonzero_vals = [x for x in all_list if x != 0.0]
        max_q = max(nonzero_vals) if nonzero_vals else 0.0
        min_q = min(nonzero_vals) if nonzero_vals else 0.0
        print(
            f"[OK] {key}: list_len={len(all_list)}, "
            f"nonzero={len(nonzero_vals)}, min_nonzero={min_q:.6f}, max={max_q:.6f} -> {out_json}"
        )

    master_output = output_dir / f"{args.output_prefix}_master.json"
    save_json(master_output, master_dict)

    summary_csv = output_dir / f"{args.output_prefix}_summary.csv"
    write_summary_csv(summary_csv, all_summary_rows)

    print("\n[DONE] Master q_hat JSON saved:")
    print(f"  {master_output}")
    print("[DONE] Summary CSV saved:")
    print(f"  {summary_csv}")
    print(f"[DONE] Available confidence keys: {list(master_dict.keys())}")


if __name__ == "__main__":
    main()
