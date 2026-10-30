#!/usr/bin/env python3
"""Recompute signed CP scores and write a ``-true.csv`` copy.

The signed one-sided conformal score is:

    cp_score = gt_diff - pred_diff

All input columns and their order are preserved. Only ``cp_score`` is replaced.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import tempfile


REQUIRED_COLUMNS = {"pred_diff", "gt_diff", "cp_score"}


def default_output_path(input_path: Path) -> Path:
    if input_path.suffix.lower() == ".csv":
        return input_path.with_name(f"{input_path.stem}-true{input_path.suffix}")
    return input_path.with_name(f"{input_path.name}-true.csv")


def parse_finite_float(value: str, column: str, line_number: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Line {line_number}: {column}={value!r} is not a number"
        ) from exc
    if not math.isfinite(number):
        raise ValueError(
            f"Line {line_number}: {column}={value!r} is not finite"
        )
    return number


def convert(input_path: Path, output_path: Path, force: bool) -> tuple[int, int, int, int]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output already exists: {output_path} (pass --force to overwrite)"
        )
    if not output_path.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output_path.parent}")

    rows: list[dict[str, str]] = []
    negative = zero = positive = 0

    with input_path.open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if reader.fieldnames is None:
            raise ValueError("Input CSV has no header")
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        for line_number, row in enumerate(reader, start=2):
            pred_diff = parse_finite_float(row["pred_diff"], "pred_diff", line_number)
            gt_diff = parse_finite_float(row["gt_diff"], "gt_diff", line_number)
            cp_score = gt_diff - pred_diff
            row["cp_score"] = repr(cp_score)
            rows.append(row)

            if cp_score < 0:
                negative += 1
            elif cp_score > 0:
                positive += 1
            else:
                zero += 1

        fieldnames = reader.fieldnames

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, output_path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)

    return len(rows), negative, zero, positive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute cp_score as gt_diff - pred_diff and create a -true CSV."
    )
    parser.add_argument("input_csv", type=Path, help="Source calibration CSV")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output path (default: INPUT_STEM-true.csv beside the input)",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite the output if it already exists"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input_csv.expanduser()
    output_path = (
        args.output.expanduser() if args.output else default_output_path(input_path)
    )
    total, negative, zero, positive = convert(input_path, output_path, args.force)
    print(f"Saved: {output_path}")
    print(
        f"Rows: {total} | negative: {negative} | zero: {zero} | positive: {positive}"
    )


if __name__ == "__main__":
    main()
