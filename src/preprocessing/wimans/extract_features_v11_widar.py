"""V11 Widar3.0 / SAGE / Kalman-Refined CSI feature extractor for WiMANS.

Applies the five physics-based sensing techniques to WiMANS 3x3x30 complex CSI:
1. Conjugate Multiplication (highest-SNR reference antenna + 1.5-60 Hz bandpass
   to suppress static-static DC while preserving amplitude-weighted dynamic terms).
2. Time-Frequency DFS Profile (STFT spectrogram across [-60, +60] Hz) converted
   to band-invariant radial velocity (m/s) using the recording's Wi-Fi band.
3. Range Refinement (RTS Kalman smoother fusing coarse ToF with fine DFS rate).
4. SAGE Multipath Estimation (top-3 dynamic paths: ToF, AoA, DFS, spread).
5. Normalized Profile & Outlier Detection (L1-normalized DFS + MAD outlier rate).

Usage:
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v11_widar.py --train-unseen
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v11_widar.py --multi-group-pilot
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
    compute_dfs_profile,
    conjugate_multiply,
    estimate_coarse_tof_series,
    kalman_smooth_range,
    normalize_profile_and_detect_outliers,
    sage_estimate_multipath,
)
from preprocessing.wimans.extract_features_v8_complex import (
    MAT_DIR_DEFAULT,
    SAMPLE_RATE_HZ,
    load_mat_csi,
)
from preprocessing.wimans.extract_features_v9_complex import extract_recording_features_v9

FEATURE_VERSION = "wimans_recording_v11_widar"
SUBCARRIER_SPACING_40MHZ_HZ = 625_000.0


def _carrier_freq_from_band(wifi_band: str | None) -> float:
    if str(wifi_band).strip() == "2.4":
        return 2.412e9
    return 5.2e9


def compute_widar_physics_profile(
    csi: np.ndarray,
    *,
    wifi_band: str | None = "5",
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> dict[str, Any]:
    """Compute Conjugate-Mult DFS, Kalman Range Refinement, SAGE multipath, and Outlier stats."""
    fc = _carrier_freq_from_band(wifi_band)
    wavelength = SPEED_OF_LIGHT / fc

    # Process each of the 3 TX streams: (T, 30, 3) -> conjugate_multiply -> (T, 30, 2)
    dfs_sum: np.ndarray | None = None
    times: np.ndarray = np.zeros(0)
    freqs: np.ndarray = np.zeros(0)
    best_tx_conj: np.ndarray | None = None
    best_tx_power = -1.0

    for tx in range(csi.shape[1]):
        # csi[:, tx, :, :] has shape (T, 3, 30) -> transpose to (T, 30, 3)
        tx_tensor = np.transpose(csi[:, tx, :, :], (0, 2, 1))
        # Normalize each packet by mean RX power across subcarriers/antennas to cancel
        # hardware AGC gain steps g(t)^2 while preserving subcarrier/antenna structure
        pkt_rms = np.sqrt(np.mean(np.abs(tx_tensor) ** 2, axis=(1, 2), keepdims=True))
        tx_norm = tx_tensor / np.where(pkt_rms > 1e-9, pkt_rms, 1.0)

        conj_csi, _ = conjugate_multiply(
            tx_norm,
            ref_antenna=None,
            sample_rate_hz=sample_rate_hz,
            bandpass_hz=(1.0, 50.0),
        )
        tx_pow = float(np.mean(np.abs(conj_csi) ** 2))
        if tx_pow > best_tx_power:
            best_tx_power = tx_pow
            best_tx_conj = conj_csi

        spec, t_arr, f_arr = compute_dfs_profile(
            conj_csi,
            sample_rate_hz=sample_rate_hz,
            win_samples=250,
            hop_samples=25,
            nfft=512,
            max_dfs_hz=60.0,
            pca_components=3,
        )
        if dfs_sum is None:
            dfs_sum = spec
            times = t_arr
            freqs = f_arr
        else:
            dfs_sum = dfs_sum + spec

    if dfs_sum is None or dfs_sum.shape[0] == 0 or best_tx_conj is None:
        return {"error": "insufficient_packets"}

    # Estimate broadband noise floor from high-frequency tail [35, 55] Hz and subtract
    noise_band = (np.abs(freqs) >= 35.0) & (np.abs(freqs) <= 55.0)
    if np.any(noise_band):
        noise_floor = np.median(dfs_sum[:, noise_band], axis=1, keepdims=True)
    else:
        noise_floor = np.min(dfs_sum, axis=1, keepdims=True)
    dfs_denoised = np.maximum(dfs_sum - 1.5 * noise_floor, 0.0)

    # Restrict to physical human velocity band: 1.0 Hz <= |f| <= 2.5 / wavelength
    max_human_hz = min(45.0, 2.5 / wavelength)
    human_mask = (np.abs(freqs) >= 1.0) & (np.abs(freqs) <= max_human_hz)
    if not np.any(human_mask):
        human_mask = np.abs(freqs) >= 1.0
    dfs_human = dfs_denoised[:, human_mask]
    freqs_human = freqs[human_mask]

    # Normalize human-band DFS profile (scale/AGC invariant) and flag MAD outlier frames
    norm_dfs, outlier_mask = normalize_profile_and_detect_outliers(dfs_human, mad_thresh=3.5)
    frame_power = np.sum(dfs_human, axis=1)
    floor_pow = max(float(np.percentile(frame_power, 20)), 1e-12)
    dfs_snr_mean = float(np.mean(frame_power) / floor_pow)
    dfs_snr_peak = float(np.max(frame_power) / floor_pow)
    active_mask = frame_power > 2.5 * floor_pow

    # Per-frame Doppler centroid & spectral spread in human velocity band
    dfs_centroid_hz = norm_dfs @ freqs_human  # (N_frames,)
    dfs_var = np.sum(norm_dfs * (freqs_human[None, :] - dfs_centroid_hz[:, None]) ** 2, axis=1)
    dfs_spread_hz = np.sqrt(np.maximum(dfs_var, 0.0))

    # Band-invariant radial velocity (m/s)
    dfs_vel_mps = -wavelength * dfs_centroid_hz
    peak_idx = np.argmax(norm_dfs, axis=1)
    peak_vel_mps = -wavelength * freqs_human[peak_idx]

    # 8-bin temporal velocity trajectory (m/s)
    vel_splits = np.array_split(dfs_vel_mps, 8)
    vel_8bin_mps = [round(float(np.mean(s)), 3) for s in vel_splits if len(s) > 0]

    # Top-3 Doppler bin energy concentration (mean over active frames or all frames)
    sel_norm = norm_dfs[active_mask] if np.any(active_mask) else norm_dfs
    top3_conc = float(np.mean(np.sum(np.sort(sel_norm, axis=1)[:, -3:], axis=1)))

    # Positive vs negative Doppler balance in human band
    pos_power = float(np.sum(dfs_human[:, freqs_human > 1.0]))
    neg_power = float(np.sum(dfs_human[:, freqs_human < -1.0]))
    pos_neg_balance = (pos_power - neg_power) / (pos_power + neg_power + 1e-12)

    # Range Refinement: coarse ToF + fine DFS -> RTS Kalman smoother
    coarse_tof_s = estimate_coarse_tof_series(
        best_tx_conj,
        win_samples=250,
        hop_samples=25,
        subcarrier_spacing_hz=SUBCARRIER_SPACING_40MHZ_HZ,
    )
    n_k = min(len(coarse_tof_s), len(dfs_vel_mps))
    coarse_range_m = SPEED_OF_LIGHT * (coarse_tof_s[:n_k] - coarse_tof_s[0])
    dt_s = float(np.mean(np.diff(times))) if len(times) > 1 else 0.025
    ks_range_m, ks_vel_mps, _ = kalman_smooth_range(
        coarse_range_m,
        dfs_vel_mps[:n_k],
        dt_s=dt_s,
    )
    ks_net_m = float(ks_range_m[-1] - ks_range_m[0]) if n_k > 0 else 0.0
    ks_excursion_m = float(np.max(ks_range_m) - np.min(ks_range_m)) if n_k > 0 else 0.0
    ks_return_ratio = abs(ks_net_m) / (ks_excursion_m + 1e-6)
    ks_vel_rms = float(np.sqrt(np.mean(ks_vel_mps ** 2))) if n_k > 0 else 0.0
    ks_vel_splits = np.array_split(ks_vel_mps, 8)
    ks_vel_8bin = [round(float(np.mean(s)), 3) for s in ks_vel_splits if len(s) > 0]

    # SAGE Multipath Estimation on peak-activity 400ms window (downsampled 4x -> 250 Hz)
    peak_frame_idx = int(np.argmax(frame_power))
    center_sample = min(max(peak_frame_idx * 25 + 125, 200), max(200, best_tx_conj.shape[0] - 200))
    win_start = max(0, center_sample - 200)
    win_end = min(best_tx_conj.shape[0], win_start + 400)
    sage_input = best_tx_conj[win_start:win_end:4]  # (~100, 30, 2) at 250 Hz

    sage_comps = sage_estimate_multipath(
        sage_input,
        num_paths=3,
        num_iters=2,
        sample_rate_hz=sample_rate_hz / 4.0,
        subcarrier_spacing_hz=SUBCARRIER_SPACING_40MHZ_HZ,
        carrier_freq_hz=fc,
        tof_range_s=(-80e-9, 160e-9),
        dfs_range_hz=(-50.0, 50.0),
        n_tof_grid=41,
        n_aoa_grid=31,
        n_dfs_grid=51,
    )
    total_sage_pow = sum(c.power for c in sage_comps) + 1e-12
    tofs_ns = [c.tof_s * 1e9 for c in sage_comps]
    aoas_deg = [float(np.degrees(c.aoa_rad)) for c in sage_comps]

    return {
        "dfs_vel_peak_abs_mps": round(float(np.max(np.abs(peak_vel_mps))), 3),
        "dfs_vel_rms_mps": round(float(np.sqrt(np.mean(dfs_vel_mps ** 2))), 3),
        "dfs_vel_8bin_mps": vel_8bin_mps,
        "dfs_spread_hz_mean": round(float(np.mean(dfs_spread_hz)), 3),
        "dfs_spread_hz_peak": round(float(np.max(dfs_spread_hz)), 3),
        "dfs_top3_concentration": round(top3_conc, 4),
        "dfs_pos_neg_balance": round(float(pos_neg_balance), 4),
        "dfs_active_frame_fraction": round(float(np.mean(active_mask)), 4),
        "dfs_outlier_fraction": round(float(np.mean(outlier_mask)), 4),
        "dfs_snr_mean": round(dfs_snr_mean, 3),
        "dfs_snr_peak": round(dfs_snr_peak, 3),
        "ks_range_net_m": round(ks_net_m, 3),
        "ks_range_excursion_m": round(ks_excursion_m, 3),
        "ks_range_return_ratio": round(float(ks_return_ratio), 4),
        "ks_vel_rms_mps": round(ks_vel_rms, 3),
        "ks_vel_8bin_mps": ks_vel_8bin,
        "sage_dominant_tof_ns": round(float(tofs_ns[0]), 2),
        "sage_dominant_aoa_deg": round(float(aoas_deg[0]), 2),
        "sage_dominant_dfs_hz": round(float(sage_comps[0].dfs_hz), 2),
        "sage_tof_spread_ns": round(float(np.std(tofs_ns)), 2),
        "sage_aoa_spread_deg": round(float(np.std(aoas_deg)), 2),
        "sage_power_ratio_top1": round(float(sage_comps[0].power / total_sage_pow), 4),
    }


def extract_recording_features_v11(
    mat_path: Path,
    *,
    wifi_band: str | None = "5",
) -> dict[str, Any]:
    """Extract V9 features + V11 Widar3.0 / SAGE / Kalman physics features."""
    v9 = extract_recording_features_v9(mat_path)
    csi, _ = load_mat_csi(mat_path)
    widar = compute_widar_physics_profile(csi, wifi_band=wifi_band)
    return {
        **v9,
        "feature_version": FEATURE_VERSION,
        "widar_physics": widar,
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
            feats = extract_recording_features_v11(mat_dir / f"{sid}.mat", wifi_band=band)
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
                print(f"[{idx}/{len(rows)}] Extracted V11 Widar features for {sid}", flush=True)
    print(f"Wrote {len(rows)} V11 feature records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V11 Widar3.0 / SAGE / Kalman CSI features.")
    parser.add_argument("--train-unseen", action="store_true", help="Extract train_cal_45 and unseen_45")
    parser.add_argument("--mat-dir", type=Path, default=MAT_DIR_DEFAULT)
    args = parser.parse_args()

    if args.train_unseen:
        _extract_from_template_jsonl(
            Path("data/processed/wimans/features_v9_train_cal_45.jsonl"),
            Path("data/processed/wimans/features_v11_train_cal_45.jsonl"),
            args.mat_dir,
        )
        _extract_from_template_jsonl(
            Path("data/processed/wimans/features_v9_unseen_45.jsonl"),
            Path("data/processed/wimans/features_v11_unseen_45.jsonl"),
            args.mat_dir,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
