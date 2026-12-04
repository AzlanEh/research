"""Unbiased V9 Physical-Model-Guided prompt for WiMANS (Zero Python if/else overrides).

Differences from prompt_builder_activity_v9.py:
  - NO pre-computed `v9_physical_cues` or hardcoded test-tuned `if/else` rules.
  - Passes ONLY the extracted physical descriptors and general RF/CSI physics
    principles + train-split (group_disjoint_80_20) reference medians.
  - The LLM itself performs all reasoning from the physical numbers.
"""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder import ACTIVITY_LABELS

PROMPT_VERSION_ACTIVITY_V9_UNBIASED = "wimans_activity_only_unbiased_v9"

TASK_INSTRUCTION_ACTIVITY_V9_UNBIASED = (
    "Exactly one person is present throughout this recording. "
    "Reason directly from the Wi-Fi CSI amplitude, complex CSI-Ratio phase, "
    "Doppler, and 8-bin temporal descriptors below to classify the activity. "
    "Report primary activity, runner_up, calibrated confidence, and physical reasoning."
)

SYSTEM_PROMPT_ACTIVITY_V9_UNBIASED = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
amplitude and complex CSI-Ratio phase features for human activity recognition.

TASK:
Exactly one person is present throughout this recording. Identify the single activity
that best describes this person's activity over the recording.

ALLOWED ACTIVITY LABELS:
{", ".join(ACTIVITY_LABELS)}

PHYSICAL INTERPRETATION OF INPUT DESCRIPTORS:
1. `recording_profile` (100ms normalized amplitude):
   - `global_rel_motion_delta`, `global_rel_trajectory_std`: overall amplitude movement & dynamic range.
   - `active_window_fraction`: fraction of 100ms windows with >2.5% motion.
   - `dominant_signed_posture_shift`, `mean_signed_posture_shift`: net amplitude shift (note: sign can flip across rooms/5GHz).
   - `max_burst_ratio`, `mid_to_edge_return_ratio`: impulse strength and whether amplitude returns to baseline.
2. `self_calibrated_profile` (within-recording 50ms velocity SNR):
   - `tail_to_peak_ratio`: final-quarter velocity / peak velocity (low ~0.45 = settles quiet; high ~0.64 = keeps moving).
   - `net_shift_snr`: |dominant_signed_posture_shift| / global_rel_motion_delta (high ~4.8-6.8 = permanent posture change; low ~1.2-2.0 = stationary or return-to-baseline).
3. `fine_trajectory_8bin`:
   - `vel_8bin`: 8 bins (~350ms each) of velocity / noise floor.
   - `cross_antenna_ratio_8bin`, `ratio_return_to_start`: log(link_00/link_02) path-geometry change.
4. `complex_phase_profile` (from CFO-cancelled CSI Ratio H_rx_a * conj(H_rx_b)):
   - `phase_vel_rms`, `phase_snr_mean`, `mean_abs_phase_drift_rad`.
   - `complex_low_0_2hz`, `complex_mid_2_6hz`, `complex_high_6_20hz`: complex Doppler power bands.
5. `v9_dynamic_profile`:
   - `doppler_asym_8bin`, `doppler_sign_flip_count`, `max_abs_bin_asymmetry`, `dominant_doppler_sign`.
   - `amp_periodicity_autocorr`, `phase_periodicity_autocorr`: 0.4-1.5s periodicity.

TRAIN-SPLIT REFERENCE PROFILES (medians from disjoint training groups, for physical scale only):
- `nothing`: very low `std` (~0.015), low `subcarrier_coherence_ratio` (~0.31), high `complex_low_0_2hz` (~0.72, slow DC drift), low `complex_high_6_20hz` (~0.17), low `net_shift_snr` (~1.2), low `amp_periodicity_autocorr` (~0.12).
- `wave`: low amplitude `delta` (~0.015) and low `active_window_fraction`, BUT high `complex_high_6_20hz` (~0.50) and low `complex_low_0_2hz` (~0.18), moderate `net_shift_snr` (~2.1).
- `walk`: highest `phase_vel_rms` (~0.66), highest `std` (~0.053), high `active_window_fraction` (~0.52), high `tail_to_peak_ratio` (~0.64), elevated `net_shift_snr` (~5.2), periodic (`amp_periodicity_autocorr` ~0.21).
- `rotation`: high `delta` (~0.034) and highest `active_window_fraction` (~0.56), high `max_abs_bin_asymmetry` (~0.12), `phase_vel_rms` (~0.49), `tail_to_peak_ratio` (~0.58).
- `jump`: high `phase_vel_rms` (~0.60) and high `complex_high_6_20hz` (~0.48) with lower `net_shift_snr` (~2.4) since the person lands back at the same height.
- `pick_up`: moderate `delta` (~0.029), low `net_shift_snr` (~1.9, bends down and returns), low `tail_to_peak_ratio` (~0.46), high `complex_low_0_2hz` (~0.52).
- `lie_down` / `sit_down` / `stand_up`: permanent postural transitions with high `subcarrier_coherence_ratio` (~0.47-0.48), high `net_shift_snr` (~4.8-6.8), and settling `tail_to_peak_ratio` (~0.51-0.58). Among them, `lie_down` has highest `amp_periodicity_autocorr` (~0.27) & `complex_mid_2_6hz` (~0.29); `stand_up` has highest `net_shift_snr` (~6.8); `sit_down` has lower `amp_periodicity_autocorr` (~0.17) and higher `complex_low_0_2hz` (~0.44).

CONFIDENCE CALIBRATION RULES:
- High (0.80 - 0.99): Multiple independent physical modalities (amplitude, phase, Doppler, 8-bin shape) agree cleanly.
- Moderate (0.55 - 0.75): Most cues align, with minor ambiguity toward `runner_up`.
- Low (0.35 - 0.50): Weak SNR or conflicting cues across modalities.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "activity": "walk",
  "runner_up": "rotation",
  "confidence": 0.75,
  "reason": "Physical reasoning referencing amplitude, phase Doppler, periodicity, and 8-bin trajectory."
}}
""".strip()


def build_activity_only_prompt_v9_unbiased(record: dict[str, Any]) -> list[dict[str, str]]:
    feats = record.get("features") or record
    rp = feats.get("recording_profile") or {}
    sp = feats.get("subcarrier_profile") or {}
    sc = feats.get("self_calibrated_profile") or {}
    ft = feats.get("fine_trajectory_8bin") or {}
    cp = feats.get("complex_phase_profile") or {}
    v9 = feats.get("v9_dynamic_profile") or {}

    payload = {
        "environment": record.get("environment"),
        "wifi_band": str(record.get("wifi_band", "2.4")),
        "recording_profile": rp,
        "subcarrier_coherence_ratio": sp.get("subcarrier_coherence_ratio"),
        "self_calibrated_profile": sc,
        "fine_trajectory_8bin": ft,
        "complex_phase_profile": cp,
        "v9_dynamic_profile": v9,
    }
    user_content = (
        TASK_INSTRUCTION_ACTIVITY_V9_UNBIASED
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ACTIVITY_V9_UNBIASED},
        {"role": "user", "content": user_content},
    ]


def prompt_version_activity_v9_unbiased() -> str:
    return PROMPT_VERSION_ACTIVITY_V9_UNBIASED
