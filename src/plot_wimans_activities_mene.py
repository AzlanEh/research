"""Generate Amplitude vs Time graphs for every WiMANS activity class.
Saves one figure per selected sample (<activity>_<sample_id>.png) plus a
combined 3x3 overview grid (all_activities_amplitude_vs_time.png) into
results/wimans/img/ (or --out-dir).
Usage (from project root):
    PYTHONPATH=src ./.venv/bin/python src/plot_wimans_activities.py
    PYTHONPATH=src ./.venv/bin/python src/plot_wimans_activities.py --per-class 2
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm.wimans.prompt_builder import ACTIVITY_LABELS

AMP_DIR_DEFAULT = Path("/mnt/external_disk/gaurav_project/wifi_csi/amp")
GROUND_TRUTH_DEFAULT = Path("experiments/wimans/activity_only_v1/ground_truth.json")
OUT_DIR_DEFAULT = Path("results/wimans/img")
SAMPLE_RATE_HZ = 1000.0


def load_csi(path: Path) -> np.ndarray:
    """Load and validate a (T, 3, 3, 30) WiMANS CSI recording."""
    if not path.exists():
        raise FileNotFoundError(f"CSI file not found: {path}")
    csi = np.load(path, allow_pickle=False)
    if csi.ndim != 4 or csi.shape[1:] != (3, 3, 30):
        raise ValueError(f"Expected shape (T, 3, 3, 30), got {csi.shape}")
    if np.iscomplexobj(csi):
        csi = np.abs(csi)
    csi = csi.astype(np.float32, copy=False)
    if not np.isfinite(csi).all():
        raise ValueError(f"CSI contains NaN or infinite values: {path}")
    return csi


def select_samples_per_activity(
    ground_truth_path: Path,
    per_class: int,
) -> dict[str, list[str]]:
    """Select up to `per_class` sorted sample IDs for each of the 9 activities."""
    gt = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    by_class: dict[str, list[str]] = defaultdict(list)
    for sid, meta in sorted(gt.items()):
        act = meta["activity"]
        if len(by_class[act]) < per_class:
            by_class[act].append(sid)
    return {act: by_class[act] for act in ACTIVITY_LABELS}


def plot_single_activity(
    csi: np.ndarray,
    activity: str,
    sample_id: str,
    out_path: Path,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> None:
    """Plot raw and normalized Amplitude vs Time for one recording."""
    t_sec = np.arange(csi.shape[0], dtype=np.float64) / sample_rate_hz
    # Per-link amplitude averaged over 30 subcarriers: shape (T, 3, 3)
    link_amp = csi.mean(axis=3)
    global_mean = csi.mean(axis=(1, 2, 3))
    global_std = csi.std(axis=(1, 2, 3))
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, dpi=160)
    fig.suptitle(
        f"WiMANS Amplitude vs Time — {activity} ({sample_id}, T={csi.shape[0]})",
        fontsize=13,
        fontweight="bold",
    )

    # Top: Global mean +/- 1 std
    ax = axes[0]
    ax.plot(t_sec, global_mean, color="navy", lw=1.2, label="Global mean amplitude")
    ax.fill_between(
        t_sec,
        global_mean - global_std,
        global_mean + global_std,
        color="steelblue",
        alpha=0.2,
        label="±1 std across links/subcarriers",
    )
    ax.set_ylabel("Raw CSI Amplitude")
    ax.set_title("Overall Mean Amplitude ± 1 Std")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    # Bottom: Per-link normalized amplitude deviation
    ax = axes[1]
    for tx in range(3):
        for rx in range(3):
            series = link_amp[:, tx, rx]
            base = max(float(np.mean(series)), 1.0)
            rel = (series - base) / base
            ax.plot(t_sec, rel, lw=0.9, alpha=0.75, label=f"link_{tx}{rx}")
    ax.axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Relative Deviation (A - mean)/mean")
    ax.set_title("Per-Link Baseline-Normalized Amplitude vs Time")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=7)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_activity_grid(
    first_samples: list[tuple[str, str, np.ndarray]],
    out_path: Path,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> None:
    """Plot a 3x3 comparison grid of Amplitude vs Time across all 9 activities."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), sharex=False, dpi=160)
    fig.suptitle(
        "WiMANS Amplitude vs Time Across All 9 Activities (Global Mean ± 1 Std)",
        fontsize=14,
        fontweight="bold",
    )
    for ax, (act, sid, csi) in zip(axes.flat, first_samples):
        t_sec = np.arange(csi.shape[0], dtype=np.float64) / sample_rate_hz
        mean_amp = csi.mean(axis=(1, 2, 3))
        std_amp = csi.std(axis=(1, 2, 3))
        ax.plot(t_sec, mean_amp, color="navy", lw=1.0)
        ax.fill_between(
            t_sec,
            mean_amp - std_amp,
            mean_amp + std_amp,
            color="steelblue",
            alpha=0.2,
        )
        ax.set_title(f"{act} ({sid})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Amplitude", fontsize=8)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Amplitude vs Time graphs for every WiMANS activity."
    )
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH_DEFAULT)
    parser.add_argument("--amp-dir", type=Path, default=AMP_DIR_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument(
        "--per-class", type=int, default=1, help="Samples to plot per activity"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected = select_samples_per_activity(args.ground_truth, args.per_class)
    grid_items: list[tuple[str, str, np.ndarray]] = []
    saved_count = 0
    for act in ACTIVITY_LABELS:
        for idx, sid in enumerate(selected[act]):
            csi = load_csi(args.amp_dir / f"{sid}.npy")
            out_file = args.out_dir / f"{act}_{sid}.png"
            plot_single_activity(csi, act, sid, out_file)
            print(f"Saved {out_file}")
            saved_count += 1
            if idx == 0:
                grid_items.append((act, sid, csi))
    if grid_items:
        grid_path = args.out_dir / "all_activities_amplitude_vs_time.png"
        plot_activity_grid(grid_items, grid_path)
        print(f"Saved {grid_path}")
        saved_count += 1
    print(f"\nDone. Generated {saved_count} graphs in {args.out_dir}")


if __name__ == "__main__":
    main()
