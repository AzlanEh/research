"""Generate clean, publication-style Amplitude vs Time graphs for every WiMANS activity.

Style matches minimalist dark-background CSI waveform figures:
  - Black background, crisp orange waveform, white arrowed Amplitude / Time axes
  - Lightly denoised (15ms rolling mean) on the highest-dynamic-range (link, subcarrier)
  - No gridlines, tick clutter, or bounding boxes

Saves one figure per activity (<activity>_<sample_id>.png) plus a combined 3x3
overview grid (all_activities_amplitude_vs_time.png) into results/wimans/img/.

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
SMOOTH_WINDOW = 250  # 25ms rolling mean removes thermal fuzz while keeping sharp spikes
LINE_COLOR = "#F27D33"
COMMON_REL_SPAN = 0.0  # Shared +/-22% relative scale so stationary vs active amplitudes compare honestly


def load_csi(path: Path) -> np.ndarray:
    """Load and validate a (T, 3, 3, 30) WiMANS CSI recording."""
    if not path.exists():
        raise FileNotFoundError(f"CSI file not found: {path}")
    csi = np.load(path, allow_pickle=False)
    if csi.ndim != 4 or csi.shape[1:] != (3, 3, 30):
        raise ValueError(f"Expected shape (T, 3, 3, 30), got {csi.shape}")
    if np.iscomplexobj(csi):
        csi = np.abs(csi)
    csi = csi.astype(np.float64, copy=False)
    if not np.isfinite(csi).all():
        raise ValueError(f"CSI contains NaN or infinite values: {path}")
    return csi


def extract_clean_waveform(csi: np.ndarray, smooth_window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Select the highest-dynamic-range link (averaged over subcarriers) and lightly denoise it."""
    # Shape: (T, 9) — averaging 30 subcarriers suppresses single-subcarrier thermal spikes
    link_means = csi.mean(axis=3).reshape(csi.shape[0], 9)
    means = link_means.mean(axis=0)
    stds = link_means.std(axis=0)
    rel_stds = np.where(means > 1.0, stds / means, 0.0)
    best_idx = int(np.argmax(rel_stds))
    sig = link_means[:, best_idx]

    if smooth_window > 1 and len(sig) > smooth_window:
        kernel = np.ones(smooth_window, dtype=np.float64) / smooth_window
        sig = np.convolve(sig, kernel, mode="valid")

    base = max(float(np.median(sig)), 1.0)
    return (sig - base) / base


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


def _draw_clean_panel(
    ax: plt.Axes,
    sig: np.ndarray,
    caption: str,
    *,
    lw: float = 1.6,
    label_size: int = 13,
    caption_size: int = 14,
) -> None:
    """Draw a single minimalist black-background Amplitude vs Time panel."""
    ax.set_facecolor("black")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    x = np.linspace(0.03, 0.94, len(sig))
    # Shared relative scale (+/-COMMON_REL_SPAN) centered at 0.50 so nothing stays flat
    half_span = max(COMMON_REL_SPAN, float(np.max(np.abs(sig))) if np.max(np.abs(sig)) > COMMON_REL_SPAN else COMMON_REL_SPAN)
    y = np.clip(0.50 + 0.36 * (sig / half_span), 0.08, 0.92)

    ax.plot(x, y, color=LINE_COLOR, lw=lw, solid_capstyle="round")

    # White arrowed axes
    ax.annotate(
        "", xy=(0.0, 0.97), xytext=(0.0, 0.04),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.6", color="white", lw=2.0),
    )
    ax.annotate(
        "", xy=(0.99, 0.04), xytext=(0.0, 0.04),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.6", color="white", lw=2.0),
    )

    ax.text(
        -0.05, 0.50, "Amplitude",
        transform=ax.transAxes, color="white", fontsize=label_size,
        rotation=90, va="center", ha="center",
    )
    ax.text(
        0.50, -0.05, "Time",
        transform=ax.transAxes, color="white", fontsize=label_size,
        va="top", ha="center",
    )
    ax.text(
        0.50, -0.15, caption,
        transform=ax.transAxes, color="white", fontsize=caption_size,
        va="top", ha="center",
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)


def plot_single_activity(
    csi: np.ndarray,
    activity: str,
    sample_id: str,
    out_path: Path,
) -> None:
    """Save a clean single-activity Amplitude vs Time figure."""
    sig = extract_clean_waveform(csi)
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=180, facecolor="black")
    fig.subplots_adjust(left=0.12, right=0.96, top=0.95, bottom=0.20)
    label = activity.replace("_", " ")
    _draw_clean_panel(ax, sig, f"Signals of {label} ({sample_id}).")
    fig.savefig(out_path, dpi=180, facecolor="black", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_activity_grid(
    first_samples: list[tuple[str, str, np.ndarray]],
    out_path: Path,
) -> None:
    """Save a 3x3 clean comparison grid across all 9 activities."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 13), dpi=180, facecolor="black")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.08, hspace=0.34, wspace=0.18)

    letters = "abcdefghi"
    for idx, (ax, (act, sid, csi)) in enumerate(zip(axes.flat, first_samples)):
        sig = extract_clean_waveform(csi)
        label = act.replace("_", " ")
        _draw_clean_panel(
            ax, sig, f"({letters[idx]}) Signals of {label}.",
            lw=1.35, label_size=11, caption_size=12,
        )

    fig.savefig(out_path, dpi=180, facecolor="black", bbox_inches="tight", pad_inches=0.30)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate clean Amplitude vs Time graphs for every WiMANS activity."
    )
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH_DEFAULT)
    parser.add_argument("--amp-dir", type=Path, default=AMP_DIR_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--per-class", type=int, default=1, help="Samples to plot per activity")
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

    print(f"\nDone. Generated {saved_count} clean graphs in {args.out_dir}")


if __name__ == "__main__":
    main()
