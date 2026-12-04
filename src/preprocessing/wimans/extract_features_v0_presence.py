"""V0 Binary Person Presence (present vs absent) CSI feature extractor for WiMANS.

Uses `group_disjoint_80_20.json` and `manifest.jsonl` to build balanced,
group-disjoint train and unseen test sets for binary presence detection:
  - `absent`: number_of_users == 0
  - `present`: number_of_users >= 1 (single-person recordings across activities,
    including stationary `nothing` to test the hardest presence boundary)

Extracts fast physics-based presence indicators using `csi_physics.py`:
  - Conjugate multiplication (Eq. 12) + PCA-denoised DFS SNR & velocity
  - Low-frequency breathing/micro-motion band (0.2 - 1.5 Hz) vs human motion (1.5 - 25 Hz)
  - Phase velocity RMS (CFO-cancelled CSI ratio) & amplitude temporal delta

Usage:
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v0_presence.py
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
)
from preprocessing.wimans.extract_features_v8_complex import (
    FRAME_25MS,
    MAT_DIR_DEFAULT,
    RX_PAIRS,
    SAMPLE_RATE_HZ,
    load_mat_csi,
)
from preprocessing.wimans.extract_features_v11_widar import _carrier_freq_from_band

FEATURE_VERSION = "wimans_presence_v0"


def extract_presence_features(
    mat_path: Path,
    *,
    wifi_band: str | None = "2.4",
) -> dict[str, Any]:
    """Extract physics-based binary presence features from a WiMANS .mat file."""
    csi, agc = load_mat_csi(mat_path)
    t_len = csi.shape[0]
    fc = _carrier_freq_from_band(wifi_band)
    wavelength = SPEED_OF_LIGHT / fc

    # 1. Amplitude temporal delta (AGC-normalized per packet)
    amp = np.abs(csi).reshape(t_len, -1)
    pkt_rms = np.sqrt(np.mean(amp ** 2, axis=1, keepdims=True))
    amp_norm = amp / np.where(pkt_rms > 1e-9, pkt_rms, 1.0)
    n25 = t_len // FRAME_25MS
    amp_25 = amp_norm[: n25 * FRAME_25MS].reshape(n25, FRAME_25MS, -1).mean(axis=1)
    amp_delta_rms = float(np.sqrt(np.mean(np.diff(amp_25, axis=0) ** 2)))
    amp_traj_std = float(np.mean(np.std(amp_25, axis=0)))

    # 2. CFO-cancelled CSI Ratio phase velocity RMS (25ms frames)
    ratios = np.zeros((t_len, 3, len(RX_PAIRS), 30), dtype=np.complex128)
    for p_idx, (rx_a, rx_b) in enumerate(RX_PAIRS):
        ratios[:, :, p_idx, :] = csi[:, :, rx_a, :] * np.conj(csi[:, :, rx_b, :])
    mag = np.abs(ratios)
    unit_ratios = ratios / np.where(mag > 1e-9, mag, 1.0)
    f25 = unit_ratios[: n25 * FRAME_25MS].reshape(n25, FRAME_25MS, 270).mean(axis=1)
    dphi_25 = np.angle(f25[1:] * np.conj(f25[:-1]))
    phase_vel_rms = float(np.sqrt(np.mean(dphi_25 ** 2)))

    # 3. Widar2.0 Eq. 12 Conjugate Multiplication + PCA-DFS SNR across TX streams
    dfs_sum: np.ndarray | None = None
    freqs = np.zeros(0)
    for tx in range(csi.shape[1]):
        tx_tensor = np.transpose(csi[:, tx, :, :], (0, 2, 1))
        p_rms = np.sqrt(np.mean(np.abs(tx_tensor) ** 2, axis=(1, 2), keepdims=True))
        tx_norm = tx_tensor / np.where(p_rms > 1e-9, p_rms, 1.0)
        conj_csi, _ = conjugate_multiply(
            tx_norm,
            sample_rate_hz=SAMPLE_RATE_HZ,
            bandpass_hz=(0.3, 50.0),
            beta_frac=0.9,
            gamma_frac=1.0,
        )
        spec, _, f_arr = compute_dfs_profile(
            conj_csi,
            sample_rate_hz=SAMPLE_RATE_HZ,
            win_samples=250,
            hop_samples=25,
            nfft=1024,
            max_dfs_hz=60.0,
            pca_components=3,
        )
        freqs = f_arr
        dfs_sum = spec if dfs_sum is None else (dfs_sum + spec)

    assert dfs_sum is not None and len(freqs) > 0
    noise_band = (np.abs(freqs) >= 35.0) & (np.abs(freqs) <= 55.0)
    noise_floor = float(np.median(dfs_sum[:, noise_band])) if np.any(noise_band) else float(np.min(dfs_sum))

    breath_band = (np.abs(freqs) >= 0.3) & (np.abs(freqs) <= 2.2)
    motion_band = (np.abs(freqs) > 2.2) & (np.abs(freqs) <= min(30.0, 2.5 / wavelength))

    breath_snr = float(np.mean(dfs_sum[:, breath_band]) / (noise_floor + 1e-12))
    motion_snr_mean = float(np.mean(dfs_sum[:, motion_band]) / (noise_floor + 1e-12))
    motion_snr_peak = float(np.max(np.mean(dfs_sum[:, motion_band], axis=1)) / (noise_floor + 1e-12))
    active_frac = float(np.mean(np.mean(dfs_sum[:, motion_band], axis=1) > 2.0 * noise_floor))

    return {
        "feature_version": FEATURE_VERSION,
        "num_packets": int(t_len),
        "amp_delta_rms": round(amp_delta_rms, 5),
        "amp_traj_std": round(amp_traj_std, 5),
        "phase_vel_rms": round(phase_vel_rms, 5),
        "breath_snr": round(breath_snr, 3),
        "motion_snr_mean": round(motion_snr_mean, 3),
        "motion_snr_peak": round(motion_snr_peak, 3),
        "dfs_active_fraction": round(active_frac, 4),
        "agc_step_count": int(np.sum(np.diff(agc) != 0)),
    }


def _select_balanced_presence(
    split_ids: list[str],
    manifest: dict[str, dict[str, Any]],
    *,
    per_class: int = 30,
    prefer_band: str | None = None,
    include_multi_user: bool = False,
) -> list[dict[str, Any]]:
    absent = [
        manifest[sid]
        for sid in split_ids
        if manifest[sid]["number_of_users"] == 0
        and (prefer_band is None or str(manifest[sid]["wifi_band"]) == prefer_band)
    ]
    present = [
        manifest[sid]
        for sid in split_ids
        if (manifest[sid]["number_of_users"] >= 1 if include_multi_user else manifest[sid]["number_of_users"] == 1)
        and (prefer_band is None or str(manifest[sid]["wifi_band"]) == prefer_band)
    ]
    rng = np.random.default_rng(42)
    abs_idx = rng.choice(len(absent), size=min(per_class, len(absent)), replace=False)
    pres_idx = rng.choice(len(present), size=min(per_class, len(present)), replace=False)

    selected = [absent[i] for i in sorted(abs_idx)] + [present[i] for i in sorted(pres_idx)]
    return selected


def _write_batch(
    records: list[dict[str, Any]],
    out_path: Path,
    mat_dir: Path,
) -> None:
    if not mat_dir.exists() or not any(mat_dir.glob("*.mat")):
        print(f"ERROR: .mat directory not available: {mat_dir}", file=sys.stderr)
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for idx, m in enumerate(records, 1):
            sid = m["sample_id"]
            band = str(m["wifi_band"])
            feats = extract_presence_features(mat_dir / f"{sid}.mat", wifi_band=band)
            label = "absent" if m["number_of_users"] == 0 else "present"
            activity = m["users"][0]["activity"] if m["users"] else "none"
            rec = {
                "sample_id": sid,
                "group_id": m["group_id"],
                "environment": m["environment"],
                "wifi_band": band,
                "number_of_users": m["number_of_users"],
                "presence": label,
                "activity": activity,
                "features": feats,
            }
            out_f.write(json.dumps(rec) + "\n")
            if idx % 20 == 0 or idx == len(records):
                print(f"[{idx}/{len(records)}] Extracted V0 presence features for {sid} ({label})", flush=True)
    print(f"Wrote {len(records)} V0 presence records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V0 binary presence CSI features.")
    parser.add_argument("--per-class", type=int, default=30)
    parser.add_argument("--full-unseen", action="store_true", help="Extract all 99 unseen 0-user + 99 matched 1-5 user samples")
    parser.add_argument("--mat-dir", type=Path, default=MAT_DIR_DEFAULT)
    args = parser.parse_args()

    manifest = {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in Path("data/processed/wimans/manifest.jsonl").open(encoding="utf-8")
    }
    split = json.loads(Path("data/processed/wimans/splits/group_disjoint_80_20.json").read_text())

    if args.full_unseen:
        test_recs = _select_balanced_presence(
            split["test"], manifest, per_class=99, prefer_band="2.4", include_multi_user=True
        )
        _write_batch(test_recs, Path("data/processed/wimans/features_v0_unseen_198.jsonl"), args.mat_dir)
        return

    # Note: test split 0-user samples are all 2.4 GHz; match 2.4 GHz on both train & test
    # so band doesn't leak presence!
    train_recs = _select_balanced_presence(split["train"], manifest, per_class=args.per_class, prefer_band="2.4")
    test_recs = _select_balanced_presence(split["test"], manifest, per_class=args.per_class, prefer_band="2.4")

    _write_batch(train_recs, Path("data/processed/wimans/features_v0_train_60.jsonl"), args.mat_dir)
    _write_batch(test_recs, Path("data/processed/wimans/features_v0_unseen_60.jsonl"), args.mat_dir)


if __name__ == "__main__":
    main()
