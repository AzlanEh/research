"""V1 User-Count Estimation (0 vs 1 vs 2+) CSI feature extractor for WiMANS.

Extends V0 binary presence (`absent` vs `present`) to 3-class occupancy:
  - `0`: empty room (`number_of_users == 0`)
  - `1`: single person (`number_of_users == 1`)
  - `2+`: multi-user (`number_of_users >= 2`, stratified across 2..5 users)

Extracts CFO-cancelled CSI-ratio phase velocity (`phase_vel_rms`, `phase_vel_90`,
`pv_active_frac`, `pv_iqr`), spectral-entropy effective rank of AGC-normalized
dynamic CSI amplitude (`amp_eff_rank`) and CSI-ratio phase (`phase_eff_rank`),
and cross-link envelope correlation (`link_mean_abs_corr`) from `2.4` GHz
group-disjoint recordings so Wi-Fi band cannot leak user count.

Usage:
    PYTHONPATH=src ./.venv/bin/python src/preprocessing/wimans/extract_features_v1_user_count.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from preprocessing.wimans.extract_features_v8_complex import (
    FRAME_25MS,
    MAT_DIR_DEFAULT,
    RX_PAIRS,
    load_mat_csi,
)

FEATURE_VERSION = "wimans_user_count_v1"
USER_COUNT_CLASSES = ("0", "1", "2+")
PHASE_VEL_PRESENCE_THRESHOLD = 0.3856  # Train-calibrated V0 midpoint


def user_count_label(num_users: int) -> str:
    """Map integer number_of_users to 3-class label ('0', '1', '2+')."""
    if num_users <= 0:
        return "0"
    if num_users == 1:
        return "1"
    return "2+"


def _effective_rank(matrix_2d: np.ndarray) -> float:
    """Compute Shannon-entropy effective SVD rank of a mean-centered matrix."""
    centered = matrix_2d - matrix_2d.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    power = svals ** 2
    total = float(np.sum(power))
    if total <= 1e-12:
        return 1.0
    probs = power / total
    return float(np.exp(-np.sum(probs * np.log(probs + 1e-12))))


def extract_user_count_features(mat_path: Path) -> dict[str, Any]:
    """Extract physics-based 0 vs 1 vs 2+ user-count features from a WiMANS .mat file."""
    csi, agc = load_mat_csi(mat_path)
    t_len = csi.shape[0]
    n25 = t_len // FRAME_25MS
    if n25 < 4:
        raise ValueError(f"Recording too short for 25ms framing: {t_len} packets")

    # 1. CFO-cancelled CSI-ratio phase velocity (25ms frames)
    ratios = np.zeros((t_len, 3, len(RX_PAIRS), 30), dtype=np.complex128)
    for p_idx, (rx_a, rx_b) in enumerate(RX_PAIRS):
        ratios[:, :, p_idx, :] = csi[:, :, rx_a, :] * np.conj(csi[:, :, rx_b, :])
    mag = np.abs(ratios)
    unit_r = ratios / np.where(mag > 1e-9, mag, 1.0)
    f25 = unit_r[: n25 * FRAME_25MS].reshape(n25, FRAME_25MS, 270).mean(axis=1)
    dphi = np.angle(f25[1:] * np.conj(f25[:-1]))
    pv_frame = np.sqrt(np.mean(dphi ** 2, axis=1))

    phase_vel_rms = float(np.sqrt(np.mean(pv_frame ** 2)))
    phase_vel_90 = float(np.percentile(pv_frame, 90))
    pv_active_frac = float(np.mean(pv_frame > PHASE_VEL_PRESENCE_THRESHOLD))
    pv_iqr = float(np.percentile(pv_frame, 75) - np.percentile(pv_frame, 25))
    phase_eff_rank = _effective_rank(f25)

    # 2. AGC-normalized dynamic amplitude effective SVD rank
    amp = np.abs(csi).reshape(t_len, -1)
    pkt_rms = np.sqrt(np.mean(amp ** 2, axis=1, keepdims=True))
    amp_norm = amp / np.where(pkt_rms > 1e-9, pkt_rms, 1.0)
    amp_25 = amp_norm[: n25 * FRAME_25MS].reshape(n25, FRAME_25MS, -1).mean(axis=1)
    amp_eff_rank = _effective_rank(amp_25)

    # 3. Cross-link envelope correlation across the 9 TX-RX links
    amp_link = np.abs(csi).reshape(t_len, 9, 30)
    link_rms = np.sqrt(np.mean(amp_link ** 2, axis=(1, 2), keepdims=True))
    amp_link_norm = amp_link / np.where(link_rms > 1e-9, link_rms, 1.0)
    link_env = amp_link_norm[: n25 * FRAME_25MS].reshape(n25, FRAME_25MS, 9, 30).mean(axis=(1, 3))
    link_c = link_env - link_env.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(link_c, axis=0, keepdims=True)
    safe_norms = np.where(norms > 1e-9, norms, 1.0)
    corr_mat = (link_c / safe_norms).T @ (link_c / safe_norms)
    off_diag = corr_mat[~np.eye(9, dtype=bool)]
    link_mean_abs_corr = float(np.mean(np.abs(off_diag)))

    return {
        "feature_version": FEATURE_VERSION,
        "num_packets": int(t_len),
        "phase_vel_rms": round(phase_vel_rms, 5),
        "phase_vel_90": round(phase_vel_90, 5),
        "pv_active_frac": round(pv_active_frac, 4),
        "pv_iqr": round(pv_iqr, 5),
        "amp_eff_rank": round(amp_eff_rank, 4),
        "phase_eff_rank": round(phase_eff_rank, 4),
        "link_mean_abs_corr": round(link_mean_abs_corr, 4),
        "agc_step_count": int(np.sum(np.diff(agc) != 0)),
    }


def _select_balanced_user_count(
    split_ids: list[str],
    manifest: dict[str, dict[str, Any]],
    *,
    per_class: int = 30,
    prefer_band: str = "2.4",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select balanced 0, 1, and 2+ (stratified across 2..5) samples from a split."""
    rng = np.random.default_rng(seed)

    pool_0 = [
        manifest[sid]
        for sid in split_ids
        if manifest[sid]["number_of_users"] == 0 and str(manifest[sid]["wifi_band"]) == prefer_band
    ]
    pool_1 = [
        manifest[sid]
        for sid in split_ids
        if manifest[sid]["number_of_users"] == 1 and str(manifest[sid]["wifi_band"]) == prefer_band
    ]
    idx_0 = sorted(rng.choice(len(pool_0), size=min(per_class, len(pool_0)), replace=False))
    idx_1 = sorted(rng.choice(len(pool_1), size=min(per_class, len(pool_1)), replace=False))
    selected = [pool_0[i] for i in idx_0] + [pool_1[i] for i in idx_1]

    # Stratify 2+ across exact user counts 2, 3, 4, 5 as evenly as possible
    pools_multi = {
        u: [
            manifest[sid]
            for sid in split_ids
            if manifest[sid]["number_of_users"] == u and str(manifest[sid]["wifi_band"]) == prefer_band
        ]
        for u in (2, 3, 4, 5)
    }
    base_q, rem = divmod(per_class, 4)
    multi_selected: list[dict[str, Any]] = []
    for k_idx, u in enumerate((2, 3, 4, 5)):
        need = base_q + (1 if k_idx < rem else 0)
        pool_u = pools_multi[u]
        chosen = sorted(rng.choice(len(pool_u), size=min(need, len(pool_u)), replace=False))
        multi_selected.extend(pool_u[i] for i in chosen)

    return selected + multi_selected


def _write_batch(records: list[dict[str, Any]], out_path: Path, mat_dir: Path) -> None:
    if not mat_dir.exists() or not any(mat_dir.glob("*.mat")):
        print(f"ERROR: .mat directory not available: {mat_dir}", file=sys.stderr)
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for idx, m in enumerate(records, 1):
            sid = m["sample_id"]
            feats = extract_user_count_features(mat_dir / f"{sid}.mat")
            uc_cls = user_count_label(int(m["number_of_users"]))
            rec = {
                "sample_id": sid,
                "group_id": m["group_id"],
                "environment": m["environment"],
                "wifi_band": str(m["wifi_band"]),
                "number_of_users": int(m["number_of_users"]),
                "user_count_class": uc_cls,
                "activities": [u["activity"] for u in m.get("users", [])],
                "features": feats,
            }
            out_f.write(json.dumps(rec) + "\n")
            if idx % 30 == 0 or idx == len(records):
                print(f"[{idx}/{len(records)}] Extracted V1 user-count features for {sid} (cls={uc_cls})", flush=True)
    print(f"Wrote {len(records)} V1 user-count records to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract V1 0/1/2+ user-count CSI features.")
    parser.add_argument("--per-class", type=int, default=30)
    parser.add_argument("--mat-dir", type=Path, default=MAT_DIR_DEFAULT)
    args = parser.parse_args()

    manifest = {
        json.loads(line)["sample_id"]: json.loads(line)
        for line in Path("data/processed/wimans/manifest.jsonl").open(encoding="utf-8")
    }
    split = json.loads(Path("data/processed/wimans/splits/group_disjoint_80_20.json").read_text())

    train_recs = _select_balanced_user_count(split["train"], manifest, per_class=args.per_class, prefer_band="2.4")
    test_recs = _select_balanced_user_count(split["test"], manifest, per_class=args.per_class, prefer_band="2.4")

    _write_batch(train_recs, Path(f"data/processed/wimans/features_v1_uc_train_{len(train_recs)}.jsonl"), args.mat_dir)
    _write_batch(test_recs, Path(f"data/processed/wimans/features_v1_uc_unseen_{len(test_recs)}.jsonl"), args.mat_dir)


if __name__ == "__main__":
    main()
