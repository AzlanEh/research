"""V9 Complex 8-Bin Signed Doppler & Periodicity CSI features from .mat files.

Extends V8 (`complex_phase_profile`) with two new physical descriptors aimed at
separating:
  - `pick_up` (two-phase bend+recover -> Doppler sign flip) vs one-way
    `sit_down`/`stand_up`/`lie_down` (single-sign Doppler burst).
  - Periodic locomotion (`walk`, `rotation`) vs non-periodic postural steps
    (`sit_down`, `stand_up`) via lagged autocorrelation (0.4s - 1.5s).

Usage:
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v9_complex.py --multi-group-pilot
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v9_complex.py --full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.wimans.extract_features_v6 import _select_multi_group_pilot
from preprocessing.wimans.extract_features_v8_complex import (
    FRAME_25MS,
    MAT_DIR_DEFAULT,
    RX_PAIRS,
    SAMPLE_RATE_HZ,
    extract_recording_features_v8,
    load_mat_csi,
)

FEATURE_VERSION = "wimans_recording_v9_complex"


def _compute_v9_dynamic_profile(csi: np.ndarray) -> dict[str, Any]:
    """Compute 8-bin signed complex Doppler asymmetry and 0.4-1.5s periodicity."""
    t_len = csi.shape[0]
    ratios = np.zeros((t_len, 3, len(RX_PAIRS), 30), dtype=np.complex128)
    for p_idx, (rx_a, rx_b) in enumerate(RX_PAIRS):
        ratios[:, :, p_idx, :] = csi[:, :, rx_a, :] * np.conj(csi[:, :, rx_b, :])

    mag = np.abs(ratios)
    unit_ratios = ratios / np.where(mag > 1e-9, mag, 1.0)

    n25 = t_len // FRAME_25MS
    f25 = unit_ratios[: n25 * FRAME_25MS].reshape(n25, FRAME_25MS, 270).mean(axis=1)
    f25_detrend = f25 - f25.mean(axis=0, keepdims=True)

    # 8-bin short-time complex Doppler asymmetry (nfft=64 at 40 Hz)
    eff_rate = SAMPLE_RATE_HZ / FRAME_25MS
    freqs = np.fft.fftfreq(64, d=1.0 / eff_rate)
    pos_mask = freqs >= 1.0
    neg_mask = freqs <= -1.0

    bin_splits = np.array_split(np.arange(n25), 8)
    asym_8bin: list[float] = []
    bin_powers: list[float] = []

    for idx in bin_splits:
        if len(idx) < 4:
            asym_8bin.append(0.0)
            bin_powers.append(0.0)
            continue
        seg = f25_detrend[idx]
        hann = np.hanning(len(idx))[:, None]
        spec = np.abs(np.fft.fft(seg * hann, n=64, axis=0)) ** 2
        psd = np.mean(spec, axis=1)
        p_pos = float(np.sum(psd[pos_mask]))
        p_neg = float(np.sum(psd[neg_mask]))
        tot = p_pos + p_neg
        bin_powers.append(tot)
        asym_8bin.append(round((p_pos - p_neg) / (tot + 1e-12), 3))

    med_power = float(np.median(bin_powers))
    active_signs = [
        1 if asym_8bin[i] > 0.03 else (-1 if asym_8bin[i] < -0.03 else 0)
        for i in range(8)
        if bin_powers[i] >= med_power
    ]
    nonzero_signs = [s for s in active_signs if s != 0]
    sign_flips = sum(
        1 for a, b in zip(nonzero_signs, nonzero_signs[1:]) if a != b
    )

    peak_bin = int(np.argmax(bin_powers))
    dominant_doppler_sign = 1 if asym_8bin[peak_bin] >= 0 else -1
    max_abs_bin_asym = max(abs(a) for a in asym_8bin)

    # Periodicity via autocorrelation of 25ms phase velocity at lags 0.4s-1.5s (16..60 frames)
    dphi_25 = np.angle(f25[1:] * np.conj(f25[:-1]))
    pv_25 = np.sqrt(np.mean(dphi_25 ** 2, axis=1))
    pv_centered = pv_25 - np.mean(pv_25)
    denom = float(np.dot(pv_centered, pv_centered))
    max_lag = min(60, len(pv_centered) // 2)
    min_lag = min(16, max(1, max_lag - 1))
    if denom > 1e-12 and max_lag > min_lag:
        acfs = [
            float(np.dot(pv_centered[:-lag], pv_centered[lag:]) / denom)
            for lag in range(min_lag, max_lag + 1)
        ]
        periodicity_autocorr = max(acfs)
    else:
        periodicity_autocorr = 0.0

    # Also compute autocorrelation of subcarrier-averaged amplitude envelope (100ms-smoothed)
    amp = np.abs(csi)
    amp_25 = amp[: n25 * FRAME_25MS].reshape(n25, FRAME_25MS, 9, 30).mean(axis=(1, 3))
    amp_25 = amp_25 / np.where(amp_25.mean(axis=0, keepdims=True) > 1.0, amp_25.mean(axis=0, keepdims=True), 1.0)
    amp_1d = np.mean(amp_25 - amp_25.mean(axis=0, keepdims=True), axis=1)
    amp_denom = float(np.dot(amp_1d, amp_1d))
    if amp_denom > 1e-12 and max_lag > min_lag:
        amp_acfs = [
            float(np.dot(amp_1d[:-lag], amp_1d[lag:]) / amp_denom)
            for lag in range(min_lag, max_lag + 1)
        ]
        amp_periodicity = max(amp_acfs)
    else:
        amp_periodicity = 0.0

    return {
        "doppler_asym_8bin": asym_8bin,
        "doppler_sign_flip_count": int(sign_flips),
        "max_abs_bin_asymmetry": round(float(max_abs_bin_asym), 3),
        "dominant_doppler_sign": int(dominant_doppler_sign),
        "phase_periodicity_autocorr": round(float(periodicity_autocorr), 3),
        "amp_periodicity_autocorr": round(float(amp_periodicity), 3),
    }


def extract_recording_features_v9(mat_path: Path) -> dict[str, Any]:
    """Extract V8 features + V9 8-bin signed Doppler & periodicity descriptors."""
    v8 = extract_recording_features_v8(mat_path)
    csi, _ = load_mat_csi(mat_path)
    v9_dyn = _compute_v9_dynamic_profile(csi)
    return {
        **v8,
        "feature_version": FEATURE_VERSION,
        "v9_dynamic_profile": v9_dyn,
    }


def _extract_batch(
    sample_ids: list[str],
    mat_dir: Path,
    out_path: Path,
    meta_map: dict[str, dict[str, Any]],
) -> None:
    if not mat_dir.exists() or not any(mat_dir.glob("*.mat")):
        print(f"ERROR: .mat directory not available: {mat_dir}", file=sys.stderr)
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for idx, sid in enumerate(sample_ids, 1):
            feats = extract_recording_features_v9(mat_dir / f"{sid}.mat")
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
                print(f"[{idx}/{len(sample_ids)}] Extracted V9 features for {sid}", flush=True)
    print(f"Wrote {len(sample_ids)} V9 feature records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V9 Complex 8-Bin Doppler & Periodicity CSI features.")
    parser.add_argument("--multi-group-pilot", action="store_true", help="Extract 45-sample multi-group pilot")
    parser.add_argument("--full", action="store_true", help="Extract all 693 test samples")
    parser.add_argument("--mat-dir", type=Path, default=MAT_DIR_DEFAULT)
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
        _extract_batch(sids, args.mat_dir, Path("data/processed/wimans/features_v9_multigroup_45.jsonl"), meta_map)
    elif args.full:
        _extract_batch(sorted(gt.keys()), args.mat_dir, Path("data/processed/wimans/features_v9_activity_only.jsonl"), meta_map)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
