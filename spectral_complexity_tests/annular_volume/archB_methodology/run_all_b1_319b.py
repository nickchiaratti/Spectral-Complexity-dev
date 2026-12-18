"""
Ordered Fail-Fast Runner for the 319-Band Clean Architecture B1-Direct Pipeline
===============================================================================
Executes all 8 active B1-Direct scripts strictly in dependency order with fail-fast
exit codes and optional `--start-at <step_name_or_index>` resuming.

Usage:
    python spectral_complexity_tests/annular_volume/run_all_b1_319b.py
    python spectral_complexity_tests/annular_volume/run_all_b1_319b.py --start-at stepB
    python spectral_complexity_tests/annular_volume/run_all_b1_319b.py --start-at 4
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

PIPELINE_STEPS: list[tuple[str, str]] = [
    ("fullstrip", "run_archB1_3em_fullstrip.py"),
    ("stepA", "stepA_fullstrip_w13_and_target_audit.py"),
    ("9target", "test_b1_9target_narrow_win_and_gm.py"),
    ("stepB", "stepB_fullstrip_roc_and_test_lead_package.py"),
    ("figB2_raw", "plot_figB2_raw_heatmaps.py"),
    ("figB2_am13", "plot_figB2_arith_mean13_heatmaps.py"),
    ("diagnostics", "plot_target_and_unknown_spectral_diagnostics.py"),
    ("stepC", "stepC_raw_roc_feature_characterization_and_gps_ref.py"),
]


def resolve_start_index(start_at: str | None) -> int:
    if start_at is None:
        return 0
    if start_at.isdigit():
        idx = int(start_at) - 1
        if 0 <= idx < len(PIPELINE_STEPS):
            return idx
        raise ValueError(f"--start-at index must be in 1..{len(PIPELINE_STEPS)}, got {start_at}")
    low = start_at.strip().lower()
    for i, (tag, fname) in enumerate(PIPELINE_STEPS):
        if low in (tag.lower(), fname.lower(), Path(fname).stem.lower()):
            return i
    valid = ", ".join(tag for tag, _ in PIPELINE_STEPS)
    raise ValueError(f"Unknown --start-at '{start_at}'. Valid step tags: {valid} (or 1..{len(PIPELINE_STEPS)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 319-band Architecture B1-Direct pipeline in dependency order.")
    parser.add_argument(
        "--start-at",
        type=str,
        default=None,
        help="Optional step tag or 1-based index to resume from (e.g., 'stepB' or '4').",
    )
    args = parser.parse_args()
    start_idx = resolve_start_index(args.start_at)

    t_all0 = time.perf_counter()
    print("=" * 96)
    print(f"Architecture B1-Direct (319-Band Clean Mask) Ordered Runner — starting at step {start_idx + 1}/{len(PIPELINE_STEPS)}")
    print("=" * 96)

    for idx in range(start_idx, len(PIPELINE_STEPS)):
        tag, fname = PIPELINE_STEPS[idx]
        script_path = SCRIPT_DIR / fname
        if not script_path.exists():
            raise FileNotFoundError(f"Pipeline script missing: {script_path}")

        print(f"\n[{idx + 1}/{len(PIPELINE_STEPS)}] Running '{tag}' -> {fname}")
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(script_path)], cwd=str(SCRIPT_DIR.parent.parent))
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            print(f"\nERROR: Step {idx + 1} ('{tag}' / {fname}) failed with exit code {proc.returncode} after {dt:.1f}s.")
            sys.exit(proc.returncode)
        print(f"  -> Completed '{tag}' in {dt:.1f}s")

    print("\n" + "=" * 96)
    print(f"All selected 319-band B1-Direct steps completed successfully in {time.perf_counter() - t_all0:.1f}s.")
    print("=" * 96)


if __name__ == "__main__":
    main()
