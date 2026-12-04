"""V8 Complex / Phase CSI Ratio & Two-Sided Doppler features from .mat files.

Extracts true complex CSI `(T, 3, 3, 30)` from WiMANS `.mat` files
(`/mnt/external_disk/gaurav_project/wifi_csi/mat/<sample_id>.mat`), computes
antenna-pair CSI Ratios `R = H_rx_a * conj(H_rx_b)` to cancel CFO/SFO phase
offsets, and extracts:
  1. `phase_vel_rms`: RMS frame-to-frame phase velocity (25ms frames) — highly
     sensitive to distant/low-SNR motion (Group 3) and limb gestures (wave).
  2. `phase_vel_noise_floor`: 20th-percentile 50ms phase velocity.
  3. `phase_snr_mean` & `phase_snr_peak`: Phase velocity relative to recording floor.
  4. `net_phase_rotation_rad`: Total unwrapped phase shift from start to end
     on the strongest CSI-ratio pair (direction-sensitive!).
  5. `two_sided_doppler_asymmetry`: (P(+f) - P(-f)) / (P(+f) + P(-f)) from
     the complex FFT of CSI Ratio `R(t)` — captures signed approach/recede or
     up/down velocity impossible to see in real-valued amplitude FFTs!
  6. `complex_doppler_bands`: `low_0_2hz`, `mid_2_6hz`, `high_6_20hz` from complex R(t).
  7. `agc_step_count`: Number of hardware AGC gain changes in the recording.
  8. `phase_vel_8bin`: 8-bin normalized phase velocity trajectory.

Usage:
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v8_complex.py --multi-group-pilot
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v8_complex.py --full
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.wimans.extract_features_v6 import _select_multi_group_pilot
from preprocessing.wimans.extract_features_v7 import extract_recording_features_v7

MAT_DIR_DEFAULT = Path("/mnt/external_disk/gaurav_project/wifi_csi/mat")
FEATURE_VERSION = "wimans_recording_v8_complex"
FRAME_25MS = 25
FRAME_50MS = 50
SAMPLE_RATE_HZ = 1000.0
RX_PAIRS = [(1, 0), (2, 0), (2, 1)]


def load_mat_csi(mat_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load complex CSI (T, 3, 3, 30) and AGC array (T,) from a WiMANS .mat file."""
    mat = sio.loadmat(mat_path)
    trace = mat["trace"]
    n_pkts = trace.shape[0]
    csi = np.zeros((n_pkts, 3, 3, 30), dtype=np.complex128)
    agc = np.zeros(n_pkts, dtype=np.int32)
    for i in range(n_pkts):
        pkt = trace[i, 0]
        arr = pkt["csi"][0, 0]
        # Handle occasional missing TX/RX dimensions cleanly if needed
        tx_n, rx_n, sub_n = arr.shape
        csi[i, :tx_n, :rx_n, :sub_n] = arr
        agc[i] = int(pkt["agc"][0, 0][0, 0])
    return csi, agc


def _compute_complex_phase_profile(
    csi: np.ndarray,
    agc: np.ndarray,
) -> dict[str, Any]:
    """Compute CFO-cancelled CSI Ratio phase velocity, signed drift, and two-sided Doppler."""
    t_len = csi.shape[0]
    # Compute 3 antenna-pair CSI ratios across all 3 TX and 30 subcarriers -> (T, 3, 3, 30)
    ratios = np.zeros((t_len, 3, len(RX_PAIRS), 30), dtype=np.complex128)
    for p_idx, (rx_a, rx_b) in enumerate(RX_PAIRS):
        ratios[:, :, p_idx, :] = csi[:, :, rx_a, :] * np.conj(csi[:, :, rx_b, :])

    # Normalize each packet's ratio magnitude to unit circle per stream (pure phase dynamics, AGC-immune)
    mag = np.abs(ratios)
    unit_ratios = ratios / np.where(mag > 1e-9, mag, 1.0)

    # Downsample complex unit ratios into 25ms (40 Hz) and 50ms (20 Hz) frames
    n25 = t_len // FRAME_25MS
    f25 = unit_ratios[: n25 * FRAME_25MS].reshape(n25, FRAME_25MS, 270).mean(axis=1)

    n50 = t_len // FRAME_50MS
    f50 = unit_ratios[: n50 * FRAME_50MS].reshape(n50, FRAME_50MS, 270).mean(axis=1)

    # Frame-to-frame phase difference angle(f[k] * conj(f[k-1]))
    dphi_25 = np.angle(f25[1:] * np.conj(f25[:-1]))  # (n25-1, 270)
    phase_vel_25 = np.sqrt(np.mean(dphi_25 ** 2, axis=1))
    phase_vel_rms = float(np.sqrt(np.mean(phase_vel_25 ** 2)))

    dphi_50 = np.angle(f50[1:] * np.conj(f50[:-1]))
    phase_vel_50 = np.sqrt(np.mean(dphi_50 ** 2, axis=1))
    pv_floor = max(float(np.percentile(phase_vel_50, 20)), 1e-4)
    phase_snr_mean = float(np.mean(phase_vel_50) / pv_floor)
    phase_snr_peak = float(np.max(phase_vel_50) / pv_floor)

    # 8-bin normalized phase velocity trajectory
    vel_splits = np.array_split(phase_vel_50, 8)
    phase_vel_8bin = [round(float(np.mean(s) / pv_floor), 2) for s in vel_splits if len(s) > 0]

    # Signed unwrapped phase drift across the recording (strongest stream)
    unwrapped = np.unwrap(np.angle(f25), axis=0)
    n_edge = min(5, n25 // 3)
    drifts = unwrapped[-n_edge:].mean(axis=0) - unwrapped[:n_edge].mean(axis=0)
    dom_drift_idx = int(np.argmax(np.abs(drifts)))
    net_phase_rotation_rad = float(drifts[dom_drift_idx])
    mean_abs_phase_drift = float(np.mean(np.abs(drifts)))

    # Two-sided complex FFT of detrended unit_ratios (25ms -> 40 Hz)
    f25_detrend = f25 - f25.mean(axis=0, keepdims=True)
    hann = np.hanning(n25)[:, None]
    spec = np.abs(np.fft.fft(f25_detrend * hann, axis=0)) ** 2
    psd = np.mean(spec, axis=1)  # (n25,)
    freqs = np.fft.fftfreq(n25, d=1.0 / (SAMPLE_RATE_HZ / FRAME_25MS))

    pos_mask = freqs >= 0.3
    neg_mask = freqs <= -0.3
    p_pos = float(np.sum(psd[pos_mask]))
    p_neg = float(np.sum(psd[neg_mask]))
    two_sided_asymmetry = (p_pos - p_neg) / (p_pos + p_neg + 1e-12)

    abs_f = np.abs(freqs)
    valid = abs_f >= 0.3
    tot_p = float(np.sum(psd[valid])) + 1e-12
    c_low = float(np.sum(psd[(abs_f >= 0.3) & (abs_f < 2.0)])) / tot_p
    c_mid = float(np.sum(psd[(abs_f >= 2.0) & (abs_f < 6.0)])) / tot_p
    c_high = float(np.sum(psd[abs_f >= 6.0])) / tot_p

    agc_steps = int(np.sum(np.diff(agc) != 0))

    return {
        "phase_vel_rms": round(phase_vel_rms, 4),
        "phase_vel_noise_floor": round(pv_floor, 4),
        "phase_snr_mean": round(phase_snr_mean, 3),
        "phase_snr_peak": round(phase_snr_peak, 3),
        "net_phase_rotation_rad": round(net_phase_rotation_rad, 3),
        "mean_abs_phase_drift_rad": round(mean_abs_phase_drift, 3),
        "two_sided_doppler_asymmetry": round(two_sided_asymmetry, 4),
        "complex_low_0_2hz": round(c_low, 4),
        "complex_mid_2_6hz": round(c_mid, 4),
        "complex_high_6_20hz": round(c_high, 4),
        "agc_step_count": agc_steps,
        "phase_vel_8bin": phase_vel_8bin,
    }


def extract_recording_features_v8(
    mat_path: Path,
) -> dict[str, Any]:
    """Extract V7 amplitude features + V8 complex phase/CSI-ratio features from .mat."""
    csi, agc = load_mat_csi(mat_path)
    amp = np.abs(csi)
    v7 = extract_recording_features_v7(amp, sample_rate_hz=SAMPLE_RATE_HZ)
    phase_profile = _compute_complex_phase_profile(csi, agc)
    return {
        **v7,
        "feature_version": FEATURE_VERSION,
        "complex_phase_profile": phase_profile,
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
            feats = extract_recording_features_v8(mat_dir / f"{sid}.mat")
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
                print(f"[{idx}/{len(sample_ids)}] Extracted V8 complex features for {sid}", flush=True)
    print(f"Wrote {len(sample_ids)} V8 feature records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V8 Complex/Phase CSI features from .mat.")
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
        _extract_batch(sids, args.mat_dir, Path("data/processed/wimans/features_v8_multigroup_45.jsonl"), meta_map)
    elif args.full:
        _extract_batch(sorted(gt.keys()), args.mat_dir, Path("data/processed/wimans/features_v8_activity_only.jsonl"), meta_map)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
