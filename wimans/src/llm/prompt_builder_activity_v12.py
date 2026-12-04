"""V12 Widar2.0 Single-Link Band-Stratified Symbolic prompt for WiMANS.

Integrates all Widar2.0 (MobiSys '18) single-link techniques:
  - Eq. 12 Conjugate Multiplication (beta/gamma by-product suppression)
  - 0.1s Segmented SAGE Joint (ToF, AoA, DFS, alpha) Estimation
  - DP Path Matching + Hampel Outlier Filter
  - RTS Kalman Range Refinement + Sec. 4.3 2D Localization Trajectory

All quartiles and class signatures are band-stratified (2.4 vs 5 GHz) and
computed strictly from `features_v12_train_cal_45.jsonl` (zero test leakage).
"""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder import ACTIVITY_LABELS
from .prompt_builder_activity_v10 import _extract_numeric_map, _to_symbolic
from .prompt_builder_activity_v11 import (
    V10_QUARTILES_BY_BAND,
    WIDAR_QUARTILES_BY_BAND,
    _norm_band_key,
)

PROMPT_VERSION_ACTIVITY_V12 = "wimans_activity_only_widar2_single_link_v12"

WIDAR2_QUARTILES_BY_BAND: dict[str, dict[str, tuple[float, float, float]]] = {
    "2.4": {
        "w2_sage_ks_range_excursion_m": (1.8445, 2.3300, 2.7825),
        "w2_sage_ks_range_return_ratio": (0.5770, 0.7729, 0.9385),
        "w2_sage_ks_vel_rms_mps": (1.4380, 1.8330, 2.2420),
        "w2_sage_aoa_span_deg": (45.0000, 67.5000, 82.5000),
        "w2_sage_aoa_std_deg": (11.1450, 16.1500, 21.2900),
        "w2_sage_dfs_rms_hz": (13.3900, 16.5600, 19.9150),
        "w2_sage_dfs_sign_flips": (4.0000, 6.0000, 8.0000),
        "w2_sage_power_cv": (1.4371, 1.8410, 2.1239),
        "w2_loc_net_displacement_m": (1.3520, 1.5230, 1.6555),
        "w2_loc_path_length_m": (9.2425, 13.3240, 17.7775),
    },
    "5": {
        "w2_sage_ks_range_excursion_m": (0.4175, 1.1330, 1.3962),
        "w2_sage_ks_range_return_ratio": (0.5861, 0.9351, 0.9910),
        "w2_sage_ks_vel_rms_mps": (0.2065, 0.2565, 0.3087),
        "w2_sage_aoa_span_deg": (75.0000, 97.5000, 105.0000),
        "w2_sage_aoa_std_deg": (17.9275, 21.4850, 29.8975),
        "w2_sage_dfs_rms_hz": (3.5325, 4.3700, 5.4175),
        "w2_sage_dfs_sign_flips": (7.0000, 8.5000, 10.0000),
        "w2_sage_power_cv": (0.6252, 0.9657, 1.2433),
        "w2_loc_net_displacement_m": (0.6458, 1.2960, 1.5373),
        "w2_loc_path_length_m": (16.2072, 19.0805, 23.2643),
    },
}

SYSTEM_PROMPT_ACTIVITY_V12 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
for human activity recognition using Widar2.0 single-link joint multipath tracking
(Eq. 12 conjugate multiplication + 0.1s segmented SAGE + DP path matching + Kalman range
refinement + 2D localization). Every metric is normalized within the recording's Wi-Fi
band (2.4 GHz or 5 GHz) into train-split quartile tokens:
VERY_LOW <= p25, LOW <= p50, HIGH <= p75, VERY_HIGH > p75.

TASK:
Exactly one person is present throughout this recording. Match the sample's band-normalized
CSI + Widar2.0/SAGE tokens against the 9 train-calibrated class signatures below.

ALLOWED ACTIVITY LABELS:
{", ".join(ACTIVITY_LABELS)}

BAND-STRATIFIED TRAIN-CALIBRATED CLASS SIGNATURES:
1. `nothing` (Stationary presence):
   - Motion: global_rel_motion_delta=VERY_LOW, active_window_fraction=VERY_LOW, global_rel_trajectory_std=VERY_LOW, net_shift_snr=VERY_LOW
   - Widar2.0/SAGE: amp_periodicity_autocorr=VERY_LOW, max_burst_ratio=VERY_HIGH, w2_sage_aoa_span_deg=VERY_LOW, w2_sage_ks_vel_rms_mps=LOW, w2_sage_dfs_rms_hz=HIGH

2. `wave` (Localized limb gesture — same low amplitude as `nothing`, separated by high Widar2.0 DFS/AoA/vel):
   - Motion: global_rel_motion_delta=VERY_LOW, active_window_fraction=VERY_LOW, global_rel_trajectory_std=VERY_LOW, net_shift_snr=LOW
   - Widar2.0/SAGE: amp_periodicity_autocorr=HIGH, max_burst_ratio=VERY_LOW, w2_sage_dfs_rms_hz=VERY_HIGH, w2_sage_ks_vel_rms_mps=VERY_HIGH, w2_sage_aoa_span_deg=HIGH, w2_sage_aoa_std_deg=HIGH

3. `walk` (Continuous locomotion — high trajectory std, high burst, broad DFS, high AoA span):
   - Motion: global_rel_motion_delta=HIGH, active_window_fraction=HIGH, global_rel_trajectory_std=VERY_HIGH, max_burst_ratio=VERY_HIGH, net_shift_snr=VERY_HIGH
   - Widar2.0/SAGE: dfs_spread_hz_mean=HIGH, amp_periodicity_autocorr=HIGH, w2_sage_dfs_rms_hz=HIGH, w2_sage_ks_vel_rms_mps=LOW, w2_sage_aoa_span_deg=HIGH, w2_sage_aoa_std_deg=HIGH

4. `rotation` (Continuous in-place turning — highest motion delta & active windows, narrowest DFS, high Kalman vel):
   - Motion: global_rel_motion_delta=VERY_HIGH, active_window_fraction=VERY_HIGH, global_rel_trajectory_std=HIGH, max_burst_ratio=HIGH, net_shift_snr=HIGH
   - Widar2.0/SAGE: dfs_spread_hz_mean=VERY_LOW, amp_periodicity_autocorr=HIGH, w2_sage_dfs_rms_hz=LOW, w2_sage_ks_vel_rms_mps=HIGH, w2_sage_aoa_span_deg=HIGH, w2_sage_aoa_std_deg=HIGH

5. `jump` (Brief vertical takeoff & landing — low trajectory std & coherence, very high Widar2.0 AoA span/std):
   - Motion: global_rel_motion_delta=HIGH, active_window_fraction=HIGH, global_rel_trajectory_std=LOW, subcarrier_coherence_ratio=LOW, net_shift_snr=LOW
   - Widar2.0/SAGE: w2_sage_aoa_std_deg=VERY_HIGH, w2_sage_aoa_span_deg=VERY_HIGH, w2_sage_ks_vel_rms_mps=VERY_LOW, w2_sage_dfs_rms_hz=LOW, amp_periodicity_autocorr=LOW

6. `pick_up` (Two-phase bend & recover — high motion/trajectory std/coherence, low net shift, low Widar2.0 DFS & AoA):
   - Motion: global_rel_motion_delta=HIGH, active_window_fraction=HIGH, global_rel_trajectory_std=HIGH, subcarrier_coherence_ratio=HIGH, net_shift_snr=LOW
   - Widar2.0/SAGE: w2_sage_dfs_rms_hz=VERY_LOW, w2_sage_ks_vel_rms_mps=LOW, w2_sage_aoa_std_deg=LOW, w2_sage_aoa_span_deg=LOW, sage_power_ratio_top1=HIGH

7. `lie_down` (Posture drop to horizontal — low motion/active windows, highest trajectory std & coherence & ToF spread):
   - Motion: global_rel_motion_delta=LOW, active_window_fraction=LOW, global_rel_trajectory_std=VERY_HIGH, subcarrier_coherence_ratio=VERY_HIGH, net_shift_snr=HIGH
   - Widar2.0/SAGE: amp_periodicity_autocorr=VERY_HIGH, sage_tof_spread_ns=VERY_HIGH, w2_sage_dfs_rms_hz=HIGH, w2_sage_ks_vel_rms_mps=HIGH, w2_sage_aoa_std_deg=LOW, w2_sage_aoa_span_deg=LOW

8. `sit_down` (Posture drop to seated — low motion/active windows, very low burst & Widar2.0 AoA std, high DFS/vel):
   - Motion: global_rel_motion_delta=LOW, active_window_fraction=LOW, global_rel_trajectory_std=HIGH, subcarrier_coherence_ratio=HIGH, net_shift_snr=HIGH, max_burst_ratio=VERY_LOW
   - Widar2.0/SAGE: w2_sage_aoa_std_deg=VERY_LOW, w2_sage_aoa_span_deg=LOW, w2_sage_dfs_rms_hz=HIGH, w2_sage_ks_vel_rms_mps=HIGH, sage_tof_spread_ns=VERY_LOW

9. `stand_up` (Posture rise to standing — low motion/active windows, very high net shift, very low Widar2.0 AoA span, low DFS/vel):
   - Motion: global_rel_motion_delta=LOW, active_window_fraction=LOW, global_rel_trajectory_std=HIGH, subcarrier_coherence_ratio=HIGH, net_shift_snr=VERY_HIGH, max_burst_ratio=HIGH
   - Widar2.0/SAGE: w2_sage_aoa_span_deg=VERY_LOW, w2_sage_aoa_std_deg=LOW, w2_sage_dfs_rms_hz=LOW, w2_sage_ks_vel_rms_mps=LOW, sage_power_ratio_top1=VERY_HIGH

CONFIDENCE CALIBRATION RULES:
- High (0.80 - 0.99): Clear match across motion and Widar2.0/SAGE tokens.
- Moderate (0.55 - 0.75): Majority of tokens match, with 1-2 tokens leaning toward `runner_up`.
- Low (0.35 - 0.50): Tokens split evenly between two signatures.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "activity": "walk",
  "runner_up": "rotation",
  "confidence": 0.75,
  "reason": "Concise comparison of band-normalized Widar2.0 tokens against the closest class signatures."
}}
""".strip()

TASK_INSTRUCTION_ACTIVITY_V12 = (
    "Exactly one person is present throughout this recording. "
    "Compare the band-normalized CSI + Widar2.0 single-link trajectory symbolic tokens "
    "against the 9 calibrated class signatures and classify the activity. "
    "Report primary activity, runner_up, calibrated confidence, and reasoning."
)


def build_activity_only_prompt_v12(record: dict[str, Any]) -> list[dict[str, str]]:
    band_key = _norm_band_key(record.get("wifi_band", "5"))
    v10_q = V10_QUARTILES_BY_BAND[band_key]
    widar_q = WIDAR_QUARTILES_BY_BAND[band_key]
    w2_q = WIDAR2_QUARTILES_BY_BAND[band_key]

    feats = record.get("features") or record
    nums = _extract_numeric_map(feats)
    symbolic = {k: _to_symbolic(nums[k], *v10_q[k]) for k in v10_q if k in nums}

    widar = feats.get("widar_physics") or {}
    widar_symbolic = {
        k: _to_symbolic(float(widar[k]), *widar_q[k])
        for k in widar_q
        if k in widar and isinstance(widar[k], (int, float))
    }

    w2 = feats.get("widar2_trajectory") or {}
    w2_symbolic = {
        k: _to_symbolic(float(w2[k]), *w2_q[k])
        for k in w2_q
        if k in w2 and isinstance(w2[k], (int, float))
    }

    ft = feats.get("fine_trajectory_8bin") or {}
    vel_8bin = ft.get("vel_8bin") or []
    vel_shape_8bin = [
        "QUIET" if v < 1.3 else ("MOD" if v < 1.8 else "ACTIVE")
        for v in vel_8bin
    ]

    payload = {
        "environment": record.get("environment"),
        "wifi_band": band_key,
        "symbolic_profile": symbolic,
        "widar_physics_symbolic": widar_symbolic,
        "widar2_symbolic": w2_symbolic,
        "w2_sage_ks_vel_8bin_mps": w2.get("w2_sage_ks_vel_8bin_mps"),
        "vel_shape_8bin": vel_shape_8bin,
        "ratio_return_to_start": ft.get("ratio_return_to_start"),
    }
    user_content = (
        TASK_INSTRUCTION_ACTIVITY_V12
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ACTIVITY_V12},
        {"role": "user", "content": user_content},
    ]


def prompt_version_activity_v12() -> str:
    return PROMPT_VERSION_ACTIVITY_V12
