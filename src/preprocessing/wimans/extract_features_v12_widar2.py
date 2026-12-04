"""V12 Widar2.0 Single-Link (Eq. 12 + Segmented SAGE + Path Matching + Kalman) extractor.

Extends V11 with the full Widar2.0 (MobiSys '18) single-link tracking pipeline:
  1. Eq. 12 Conjugate Multiplication (beta_frac=0.9, gamma_frac=1.0) to suppress
     the mirrored Doppler/ToF/AoA by-product term.
  2. Segmented SAGE (0.1s windows across the full recording) -> 3 multipath
     components per segment.
  3. DP Path Matching + Hampel Filter (`match_multipath_segments`) to track the
     target reflection trajectory (ToF, AoA, DFS, power) across segments.
  4. RTS Kalman Smoother (`kalman_smooth_range`) fusing SAGE-matched ToF and DFS.

Usage:
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v12_widar2.py --train-unseen
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.wimans.csi_physics import (
    SPEED_OF_LIGHT,
    conjugate_multiply,
    kalman_smooth_range,
    match_multipath_segments,
    sage_estimate_multipath,
)
from preprocessing.wimans.extract_features_v8_complex import (
    MAT_DIR_DEFAULT,
    SAMPLE_RATE_HZ,
    load_mat_csi,
)
from preprocessing.wimans.extract_features_v11_widar import (
    SUBCARRIER_SPACING_40MHZ_HZ,
    _carrier_freq_from_band,
    extract_recording_features_v11,
)

FEATURE_VERSION = "wimans_recording_v12_widar2"


def compute_widar2_trajectory_profile(
    csi: np.ndarray,
    *,
    wifi_band: str | None = "5",
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> dict[str, Any]:
    """Run Widar2.0 single-link Eq. 12 + 0.1s SAGE + Path Matching + Kalman Smoother."""
    fc = _carrier_freq_from_band(wifi_band)
    wavelength = SPEED_OF_LIGHT / fc

    # Select strongest TX stream after per-packet RMS normalization & Eq. 12 conj mult
    best_conj: np.ndarray | None = None
    best_pow = -1.0
    for tx in range(csi.shape[1]):
        tx_tensor = np.transpose(csi[:, tx, :, :], (0, 2, 1))
        pkt_rms = np.sqrt(np.mean(np.abs(tx_tensor) ** 2, axis=(1, 2), keepdims=True))
        tx_norm = tx_tensor / np.where(pkt_rms > 1e-9, pkt_rms, 1.0)
        conj_csi, _ = conjugate_multiply(
            tx_norm,
            ref_antenna=None,
            sample_rate_hz=sample_rate_hz,
            bandpass_hz=(1.5, 60.0),
            beta_frac=0.9,
            gamma_frac=1.0,
            keep_ref_antenna=False,
        )
        p = float(np.mean(np.abs(conj_csi) ** 2))
        if p > best_pow:
            best_pow = p
            best_conj = conj_csi

    if best_conj is None or best_conj.shape[0] < 200:
        return {"error": "insufficient_packets"}

    # 0.1s (100-sample) non-overlapping segments, downsampled 4x -> 250 Hz
    seg_len = 100
    segments = []
    for start in range(0, best_conj.shape[0] - seg_len + 1, seg_len):
        seg = best_conj[start : start + seg_len : 4]
        comps = sage_estimate_multipath(
            seg,
            num_paths=3,
            num_iters=2,
            sample_rate_hz=sample_rate_hz / 4.0,
            subcarrier_spacing_hz=SUBCARRIER_SPACING_40MHZ_HZ,
            carrier_freq_hz=fc,
            tof_range_s=(-80e-9, 160e-9),
            dfs_range_hz=(-50.0, 50.0),
            n_tof_grid=31,
            n_aoa_grid=25,
            n_dfs_grid=41,
        )
        segments.append(comps)

    if len(segments) < 3:
        return {"error": "insufficient_segments"}

    tof_s, aoa_rad, dfs_hz, power = match_multipath_segments(segments)
    coarse_range_m = SPEED_OF_LIGHT * (tof_s - tof_s[0])
    dfs_vel_mps = -wavelength * dfs_hz
    smooth_r, smooth_v, _ = kalman_smooth_range(coarse_range_m, dfs_vel_mps, dt_s=0.1)

    r_net = float(smooth_r[-1] - smooth_r[0])
    r_exc = float(np.max(smooth_r) - np.min(smooth_r))
    r_ret = abs(r_net) / (r_exc + 1e-6)
    v_rms = float(np.sqrt(np.mean(smooth_v ** 2)))
    v_splits = np.array_split(smooth_v, 8)
    v_8bin = [round(float(np.mean(s)), 3) for s in v_splits if len(s) > 0]

    aoa_deg = np.degrees(aoa_rad)
    aoa_span = float(np.max(aoa_deg) - np.min(aoa_deg))
    aoa_std = float(np.std(aoa_deg))

    # Count significant DFS direction reversals along matched trajectory
    signs = [1 if d > 2.0 else (-1 if d < -2.0 else 0) for d in dfs_hz]
    nz_signs = [s for s in signs if s != 0]
    dfs_flips = sum(1 for a, b in zip(nz_signs, nz_signs[1:]) if a != b)
    pow_cv = float(np.std(power) / (np.mean(power) + 1e-12))

    # Widar2.0 Sec. 4.3 Localization Model: polar-to-2D relative trajectory from (range, AoA)
    # Using canonical baseline offset d_0 = 2.0m so range > 0, x = r*cos(aoa), y = r*sin(aoa)
    r_pos = np.maximum(0.5, 2.0 + (smooth_r - smooth_r[0]))
    loc_x = r_pos * np.cos(aoa_rad)
    loc_y = r_pos * np.sin(aoa_rad)
    loc_net_disp = float(np.hypot(loc_x[-1] - loc_x[0], loc_y[-1] - loc_y[0]))
    loc_path_len = float(np.sum(np.hypot(np.diff(loc_x), np.diff(loc_y))))

    return {
        "w2_num_segments": len(segments),
        "w2_sage_ks_range_net_m": round(r_net, 3),
        "w2_sage_ks_range_excursion_m": round(r_exc, 3),
        "w2_sage_ks_range_return_ratio": round(r_ret, 4),
        "w2_sage_ks_vel_rms_mps": round(v_rms, 3),
        "w2_sage_ks_vel_8bin_mps": v_8bin,
        "w2_sage_aoa_span_deg": round(aoa_span, 2),
        "w2_sage_aoa_std_deg": round(aoa_std, 2),
        "w2_sage_dfs_rms_hz": round(float(np.sqrt(np.mean(dfs_hz ** 2))), 2),
        "w2_sage_dfs_sign_flips": int(dfs_flips),
        "w2_sage_power_cv": round(pow_cv, 4),
        "w2_loc_net_displacement_m": round(loc_net_disp, 3),
        "w2_loc_path_length_m": round(loc_path_len, 3),
    }


def extract_recording_features_v12(
    mat_path: Path,
    *,
    wifi_band: str | None = "5",
) -> dict[str, Any]:
    """Extract V11 features + V12 Widar2.0 single-link trajectory features."""
    v11 = extract_recording_features_v11(mat_path, wifi_band=wifi_band)
    csi, _ = load_mat_csi(mat_path)
    w2 = compute_widar2_trajectory_profile(csi, wifi_band=wifi_band)
    return {
        **v11,
        "feature_version": FEATURE_VERSION,
        "widar2_trajectory": w2,
    }


def _extract_from_template_jsonl(
    template_path: Path,
    out_path: Path,
    mat_dir: Path,
) -> None:
    if not mat_dir.exists() or not any(mat_dir.glob("*.mat")):
        print(f"ERROR: .mat directory not available: {mat_dir}", file=sys.stderr)
        sys.exit(1)

    rows = [json.loads(line) for line in template_path.open(encoding="utf-8") if line.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for idx, row in enumerate(rows, 1):
            sid = row["sample_id"]
            band = row.get("wifi_band", "5")
            feats = extract_recording_features_v12(mat_dir / f"{sid}.mat", wifi_band=band)
            rec = {
                "sample_id": sid,
                "group_id": row.get("group_id"),
                "environment": row.get("environment"),
                "wifi_band": band,
                "activity": row.get("activity"),
                "features": feats,
            }
            out_f.write(json.dumps(rec) + "\n")
            if idx % 15 == 0 or idx == len(rows):
                print(f"[{idx}/{len(rows)}] Extracted V12 Widar2.0 features for {sid}", flush=True)
    print(f"Wrote {len(rows)} V12 feature records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V12 Widar2.0 single-link CSI features.")
    parser.add_argument("--train-unseen", action="store_true", help="Extract train_cal_45 and unseen_45")
    parser.add_argument("--mat-dir", type=Path, default=MAT_DIR_DEFAULT)
    args = parser.parse_args()

    if args.train_unseen:
        _extract_from_template_jsonl(
            Path("data/processed/wimans/features_v9_train_cal_45.jsonl"),
            Path("data/processed/wimans/features_v12_train_cal_45.jsonl"),
            args.mat_dir,
        )
        _extract_from_template_jsonl(
            Path("data/processed/wimans/features_v9_unseen_45.jsonl"),
            Path("data/processed/wimans/features_v12_unseen_45.jsonl"),
            args.mat_dir,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
