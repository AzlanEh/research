"""V7 Fine 8-Bin Trajectory & Cross-Antenna Ratio WiMANS CSI features.

Extends V6 (`self_calibrated_profile`) with an 8-bin (~350ms/bin) temporal
profile designed to resolve the coarse 4-quarter blurring in V6:
  1. `vel_8bin`: 50ms subcarrier-RMS velocity averaged per bin and divided by
     `noise_floor_vel_50ms` (1.0 = quiet floor, >1.6 = active motion).
  2. `cross_antenna_ratio_8bin`: log(link_00 / link_02) relative to bin 0,
     cancelling common-mode AGC/room drift to expose step vs U-dip vs oscillation.
  3. `active_bins_8`: Count of bins (0..8) with `vel_8bin >= 1.6`.
  4. `peak_bin_index`: Bin index (0..7) of peak velocity.
  5. `ratio_return_to_start`: |ratio[7]| / (max(|ratio|) + 1e-4) (0 = returns, 1 = permanent shift).

Usage:
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v7.py --multi-group-pilot
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v7.py --full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.wimans.extract_features_v5 import (
    AMP_DIR_DEFAULT,
    FRAME_50MS,
    SAMPLE_RATE_HZ,
    _downsample_frames,
)
from preprocessing.wimans.extract_features_v6 import (
    _select_multi_group_pilot,
    extract_recording_features_v6,
)

FEATURE_VERSION = "wimans_recording_v7"
NUM_BINS = 8


def _compute_fine_trajectory_8bin(
    x: np.ndarray,
    noise_floor_vel_50ms: float,
) -> dict[str, Any]:
    """Compute 8-bin (~350ms) normalized velocity and cross-antenna log-ratio trajectory."""
    frames_50ms = _downsample_frames(x, FRAME_50MS)
    means = frames_50ms.mean(axis=0, keepdims=True)
    safe_means = np.where(np.abs(means) > 1.0, means, 1.0)
    norm = frames_50ms / safe_means
    vel = np.sqrt(np.mean(np.diff(norm, axis=0) ** 2, axis=1))
    safe_floor = max(float(noise_floor_vel_50ms), 1e-4)

    vel_splits = np.array_split(vel, NUM_BINS)
    vel_8bin = [round(float(np.mean(s) / safe_floor), 2) for s in vel_splits if len(s) > 0]

    # Cross-antenna ratio: log(link_00 / link_02) across 8 bins, anchored at bin 0
    pkt_splits = np.array_split(np.arange(x.shape[0]), NUM_BINS)
    raw_ratios = []
    for idx in pkt_splits:
        l00 = float(np.mean(x[idx, 0, 0, :]))
        l02 = float(np.mean(x[idx, 0, 2, :]))
        raw_ratios.append(float(np.log((max(l00, 1e-3)) / (max(l02, 1e-3)))))
    r0 = raw_ratios[0]
    cross_antenna_ratio_8bin = [round(r - r0, 3) for r in raw_ratios]

    max_abs_ratio = max(abs(r) for r in cross_antenna_ratio_8bin)
    ratio_return_to_start = (
        abs(cross_antenna_ratio_8bin[-1]) / (max_abs_ratio + 1e-4)
        if max_abs_ratio > 1e-4
        else 0.0
    )

    active_bins_8 = int(sum(1 for v in vel_8bin if v >= 1.6))
    peak_bin_index = int(np.argmax(vel_8bin))

    return {
        "vel_8bin": vel_8bin,
        "cross_antenna_ratio_8bin": cross_antenna_ratio_8bin,
        "active_bins_8": active_bins_8,
        "peak_bin_index": peak_bin_index,
        "ratio_return_to_start": round(float(ratio_return_to_start), 3),
    }


def extract_recording_features_v7(
    csi: np.ndarray,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> dict[str, Any]:
    """Extract V6 features + V7 8-bin fine temporal & cross-antenna ratio trajectory."""
    v6 = extract_recording_features_v6(csi, sample_rate_hz=sample_rate_hz)
    x = np.asarray(csi, dtype=np.float64)
    nf50 = float(v6["self_calibrated_profile"]["noise_floor_vel_50ms"])
    fine_traj = _compute_fine_trajectory_8bin(x, nf50)
    return {
        **v6,
        "feature_version": FEATURE_VERSION,
        "fine_trajectory_8bin": fine_traj,
    }


def _extract_batch(
    sample_ids: list[str],
    amp_dir: Path,
    out_path: Path,
    meta_map: dict[str, dict[str, Any]],
) -> None:
    if not amp_dir.exists() or not any(amp_dir.glob("*.npy")):
        print(f"ERROR: Raw amplitude directory not available: {amp_dir}", file=sys.stderr)
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for idx, sid in enumerate(sample_ids, 1):
            csi = np.load(amp_dir / f"{sid}.npy")
            feats = extract_recording_features_v7(csi)
            meta = meta_map.get(sid, {})
            rec = {
                "sample_id": sid,
                "group_id": meta.get("group_id"),
                "environment": meta.get("environment"),
                "wifi_band": meta.get("wifi_band"),
                "features": feats,
            }
            out_f.write(json.dumps(rec) + "\n")
            if idx % 15 == 0 or idx == len(sample_ids):
                print(f"[{idx}/{len(sample_ids)}] Extracted V7 features for {sid}", flush=True)
    print(f"Wrote {len(sample_ids)} V7 feature records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V7 Fine 8-Bin CSI features.")
    parser.add_argument("--multi-group-pilot", action="store_true", help="Extract 45 samples spread across all test groups")
    parser.add_argument("--full", action="store_true", help="Extract all 693 test samples")
    parser.add_argument("--amp-dir", type=Path, default=AMP_DIR_DEFAULT)
    args = parser.parse_args()

    gt = json.loads(Path("experiments/wimans/activity_only_v1/ground_truth.json").read_text())
    meta_map: dict[str, dict[str, Any]] = {}
    v5_full = Path("data/processed/wimans/features_v5_activity_only.jsonl")
    if v5_full.exists():
        for line in v5_full.open():
            r = json.loads(line)
            meta_map[r["sample_id"]] = r

    if args.multi_group_pilot:
        sids = _select_multi_group_pilot(gt, meta_map, per_class=5)
        _extract_batch(sids, args.amp_dir, Path("data/processed/wimans/features_v7_multigroup_45.jsonl"), meta_map)
    elif args.full:
        _extract_batch(sorted(gt.keys()), args.amp_dir, Path("data/processed/wimans/features_v7_activity_only.jsonl"), meta_map)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
