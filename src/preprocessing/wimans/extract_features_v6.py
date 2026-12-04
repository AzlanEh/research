"""Self-Calibrated Noise-Floor & Band-Invariant WiMANS CSI features (v6).

V6 solves the cross-group / cross-band generalization gap discovered in V5.1
(53.5% on Group 1 vs 20-31% on unseen groups; 31.6% at 2.4 GHz vs 24.9% at 5 GHz):

Key physical insight:
  2.4 GHz and 5 GHz have different ambient noise floors, wavelength-dependent
  Doppler scaling, and subcarrier coherence baselines. Hardcoded thresholds on
  raw relative delta, coherence, or high/low Doppler ratio fail across bands/rooms.

V6 adds `self_calibrated_profile` computed relative to each recording's OWN
quietest windows (20th-percentile noise floor), plus band-invariant temporal-shape
and velocity-concentration descriptors:
  1. `noise_floor_vel_50ms`: 20th-percentile 50ms subcarrier RMS velocity (recording baseline).
  2. `mean_snr_50ms`: mean(vel_50ms) / noise_floor_vel_50ms (scale-invariant motion level).
  3. `peak_snr_50ms`: max(vel_50ms) / noise_floor_vel_50ms (impulsive burst SNR).
  4. `adaptive_active_fraction`: Fraction of 50ms frames > 1.8 * noise_floor_vel_50ms
     (and > 0.015), separating brief impulses/transitions from continuous locomotion.
  5. `impulse_concentration`: Fraction of total excess velocity (above noise floor)
     concentrated in the top 15% fastest 50ms frames (high for jump/transitions, low for walk/nothing).
  6. `tail_to_peak_snr_ratio`: Mean velocity in final 25% / peak 50ms velocity
     (low for settled transitions sit/stand/lie; higher for continuous walk/rotation).
  7. `net_shift_snr`: |dominant_signed_posture_shift| / (global_rel_motion_delta + 1e-4)
     (high for one-way posture transitions, low for cyclical/return-to-baseline).

Usage:
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v6.py --multi-group-pilot
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v6.py --full
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.wimans.extract_features_v5 import (
    AMP_DIR_DEFAULT,
    FRAME_50MS,
    SAMPLE_RATE_HZ,
    _downsample_frames,
    extract_recording_features_v5,
)

FEATURE_VERSION = "wimans_recording_v6"


def _compute_self_calibrated_profile(
    x: np.ndarray,
    recording_profile: dict[str, Any],
) -> dict[str, Any]:
    """Compute within-recording noise-floor-calibrated SNR and temporal concentration."""
    frames_50ms = _downsample_frames(x, FRAME_50MS)
    means = frames_50ms.mean(axis=0, keepdims=True)
    safe_means = np.where(np.abs(means) > 1.0, means, 1.0)
    norm = frames_50ms / safe_means

    # 50ms frame-to-frame RMS fractional velocity across all 270 (link x sub) streams
    vel = np.sqrt(np.mean(np.diff(norm, axis=0) ** 2, axis=1))
    noise_floor = float(np.percentile(vel, 20))
    safe_floor = max(noise_floor, 1e-4)

    mean_snr = float(np.mean(vel) / safe_floor)
    peak_snr = float(np.max(vel) / safe_floor)
    adaptive_active_fraction = float(
        np.mean((vel > 1.8 * safe_floor) & (vel > 0.015))
    )

    excess = np.maximum(vel - safe_floor, 0.0)
    total_excess = float(np.sum(excess))
    top_k = max(1, int(np.ceil(0.15 * len(vel))))
    top_excess = float(np.sum(np.sort(excess)[-top_k:]))
    impulse_concentration = top_excess / (total_excess + 1e-6)

    n_tail = max(1, len(vel) // 4)
    tail_vel = float(np.mean(vel[-n_tail:]))
    tail_to_peak_ratio = tail_vel / (float(np.max(vel)) + 1e-6)

    dom_shift = abs(float(recording_profile.get("dominant_signed_posture_shift", 0.0)))
    rel_delta = float(recording_profile.get("global_rel_motion_delta", 0.0))
    net_shift_snr = dom_shift / (rel_delta + 1e-4)

    return {
        "noise_floor_vel_50ms": round(noise_floor, 4),
        "mean_snr_50ms": round(mean_snr, 3),
        "peak_snr_50ms": round(peak_snr, 3),
        "adaptive_active_fraction": round(adaptive_active_fraction, 3),
        "impulse_concentration": round(impulse_concentration, 3),
        "tail_to_peak_ratio": round(tail_to_peak_ratio, 3),
        "net_shift_snr": round(net_shift_snr, 3),
    }


def extract_recording_features_v6(
    csi: np.ndarray,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> dict[str, Any]:
    """Extract V5 features + V6 self-calibrated noise-floor-normalized descriptors."""
    v5 = extract_recording_features_v5(csi, sample_rate_hz=sample_rate_hz)
    x = np.asarray(csi, dtype=np.float64)
    sc_profile = _compute_self_calibrated_profile(x, v5["recording_profile"])
    return {
        **v5,
        "feature_version": FEATURE_VERSION,
        "self_calibrated_profile": sc_profile,
    }


def _select_multi_group_pilot(
    gt: dict[str, Any],
    meta_map: dict[str, dict[str, Any]],
    per_class: int = 5,
) -> list[str]:
    """Select a balanced subset spread evenly across test groups/environments/bands."""
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sid, info in sorted(gt.items()):
        grp = str(meta_map.get(sid, {}).get("group_id", info.get("group_id", "")))
        by_class[info["activity"]].append((grp, sid))

    selected: list[str] = []
    for act in sorted(by_class.keys()):
        # Group by group_id, pick 1 from distinct groups round-robin
        by_grp: dict[str, list[str]] = defaultdict(list)
        for grp, sid in by_class[act]:
            by_grp[grp].append(sid)
        grps = sorted(by_grp.keys())
        picked: list[str] = []
        idx = 0
        while len(picked) < per_class and idx < 20:
            g = grps[idx % len(grps)]
            pos = idx // len(grps)
            if pos < len(by_grp[g]):
                picked.append(by_grp[g][pos])
            idx += 1
        selected.extend(picked)
    return selected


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
            feats = extract_recording_features_v6(csi)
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
                print(f"[{idx}/{len(sample_ids)}] Extracted V6 features for {sid}", flush=True)
    print(f"Wrote {len(sample_ids)} V6 feature records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V6 Self-Calibrated CSI features.")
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
        _extract_batch(sids, args.amp_dir, Path("data/processed/wimans/features_v6_multigroup_45.jsonl"), meta_map)
    elif args.full:
        _extract_batch(sorted(gt.keys()), args.amp_dir, Path("data/processed/wimans/features_v6_activity_only.jsonl"), meta_map)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
