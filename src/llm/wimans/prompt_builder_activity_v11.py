"""V11 Widar3.0-Guided Band-Stratified Symbolic Train-Quartile prompt for WiMANS.

Fixes both:
  1. The 2.4 GHz vs 5 GHz domain shift (separate train-only quartiles per band).
  2. The V10 prompt-rule mismatch (replaces stale V10 class rules with exact
     band-stratified train-split class signatures across V10 + Widar3.0/SAGE tokens).
"""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder import ACTIVITY_LABELS
from .prompt_builder_activity_v10 import _extract_numeric_map, _to_symbolic

PROMPT_VERSION_ACTIVITY_V11 = "wimans_activity_only_widar_calibrated_v11"

# Band-stratified V10 quartiles computed strictly from features_v11_train_cal_45.jsonl
V10_QUARTILES_BY_BAND: dict[str, dict[str, tuple[float, float, float]]] = {
    "2.4": {
        "global_rel_motion_delta": (0.0218, 0.0255, 0.0318),
        "global_rel_trajectory_std": (0.0309, 0.0420, 0.0500),
        "active_window_fraction": (0.3265, 0.3790, 0.5275),
        "max_burst_ratio": (4.4500, 5.4000, 6.9500),
        "subcarrier_coherence_ratio": (0.4261, 0.4706, 0.5248),
        "tail_to_peak_ratio": (0.5380, 0.5810, 0.6430),
        "net_shift_snr": (1.3925, 2.2580, 5.3215),
        "phase_vel_rms": (0.5462, 0.6817, 0.7479),
        "complex_low_0_2hz": (0.1772, 0.3134, 0.4213),
        "complex_mid_2_6hz": (0.1682, 0.2011, 0.2503),
        "complex_high_6_20hz": (0.3517, 0.5002, 0.5896),
        "amp_periodicity_autocorr": (0.1295, 0.1810, 0.2420),
        "max_abs_bin_asymmetry": (0.0580, 0.0870, 0.1310),
    },
    "5": {
        "global_rel_motion_delta": (0.0156, 0.0236, 0.0354),
        "global_rel_trajectory_std": (0.0243, 0.0314, 0.0476),
        "active_window_fraction": (0.1552, 0.3445, 0.5580),
        "max_burst_ratio": (5.1250, 6.2500, 7.5000),
        "subcarrier_coherence_ratio": (0.3985, 0.4279, 0.4710),
        "tail_to_peak_ratio": (0.4680, 0.5810, 0.6078),
        "net_shift_snr": (2.0355, 3.3825, 4.7397),
        "phase_vel_rms": (0.1893, 0.2388, 0.2526),
        "complex_low_0_2hz": (0.4017, 0.5195, 0.5852),
        "complex_mid_2_6hz": (0.1896, 0.2864, 0.3332),
        "complex_high_6_20hz": (0.1589, 0.1994, 0.2388),
        "amp_periodicity_autocorr": (0.1527, 0.1845, 0.2360),
        "max_abs_bin_asymmetry": (0.0728, 0.1065, 0.1385),
    },
}

# Band-stratified Widar3.0/SAGE/Kalman quartiles computed strictly from features_v11_train_cal_45.jsonl
WIDAR_QUARTILES_BY_BAND: dict[str, dict[str, tuple[float, float, float]]] = {
    "2.4": {
        "dfs_vel_rms_mps": (0.4950, 0.5430, 0.6335),
        "dfs_spread_hz_mean": (10.3955, 10.6500, 10.9555),
        "dfs_top3_concentration": (0.3614, 0.3814, 0.3943),
        "dfs_active_frame_fraction": (0.2907, 0.3981, 0.4851),
        "dfs_snr_mean": (2.1330, 2.6600, 3.2460),
        "ks_range_excursion_m": (0.9880, 1.5950, 3.0405),
        "ks_range_return_ratio": (0.7447, 0.9619, 0.9992),
        "ks_vel_rms_mps": (0.4680, 0.5140, 0.6115),
        "sage_tof_spread_ns": (25.6700, 79.2000, 87.6800),
        "sage_aoa_spread_deg": (6.5700, 12.3300, 25.2150),
        "sage_power_ratio_top1": (0.4201, 0.4398, 0.4918),
    },
    "5": {
        "dfs_vel_rms_mps": (0.1168, 0.1545, 0.2433),
        "dfs_spread_hz_mean": (14.7777, 16.3505, 18.1958),
        "dfs_top3_concentration": (0.2325, 0.2964, 0.3206),
        "dfs_active_frame_fraction": (0.1124, 0.1746, 0.2255),
        "dfs_snr_mean": (1.5975, 1.7115, 1.8697),
        "ks_range_excursion_m": (5.7975, 10.8595, 42.5168),
        "ks_range_return_ratio": (0.7534, 0.8936, 1.0000),
        "ks_vel_rms_mps": (0.1545, 0.3365, 0.4825),
        "sage_tof_spread_ns": (39.1300, 50.0400, 65.7100),
        "sage_aoa_spread_deg": (3.5375, 10.0000, 11.0325),
        "sage_power_ratio_top1": (0.3927, 0.4143, 0.4660),
    },
}

SYSTEM_PROMPT_ACTIVITY_V11 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
for human activity recognition. Every metric has been normalized within the recording's
Wi-Fi band (2.4 GHz or 5 GHz) into train-split quartile tokens:
VERY_LOW <= p25, LOW <= p50, HIGH <= p75, VERY_HIGH > p75.

TASK:
Exactly one person is present throughout this recording. Match the sample's band-normalized
CSI + Widar3.0/SAGE tokens against the 9 train-calibrated class signatures below.

ALLOWED ACTIVITY LABELS:
{", ".join(ACTIVITY_LABELS)}

BAND-STRATIFIED TRAIN-CALIBRATED CLASS SIGNATURES:
1. `nothing` (Stationary presence):
   - Motion: global_rel_motion_delta=VERY_LOW, active_window_fraction=VERY_LOW, global_rel_trajectory_std=VERY_LOW, subcarrier_coherence_ratio=VERY_LOW, net_shift_snr=VERY_LOW
   - Widar/SAGE: amp_periodicity_autocorr=VERY_LOW, dfs_spread_hz_mean=VERY_HIGH, max_burst_ratio=VERY_HIGH, sage_aoa_spread_deg=VERY_HIGH, sage_tof_spread_ns=LOW

2. `wave` (Localized limb gesture — same low amplitude as `nothing`, separated by periodicity & burst/AoA):
   - Motion: global_rel_motion_delta=VERY_LOW, active_window_fraction=VERY_LOW, global_rel_trajectory_std=VERY_LOW, subcarrier_coherence_ratio=VERY_LOW, net_shift_snr=LOW
   - Widar/SAGE: amp_periodicity_autocorr=HIGH, dfs_spread_hz_mean=HIGH, max_burst_ratio=VERY_LOW, sage_aoa_spread_deg=LOW, dfs_active_frame_fraction=HIGH

3. `walk` (Continuous locomotion — high trajectory std, high burst, broad DFS, low ToF/AoA spread):
   - Motion: global_rel_motion_delta=HIGH, active_window_fraction=HIGH, global_rel_trajectory_std=VERY_HIGH, max_burst_ratio=VERY_HIGH, net_shift_snr=VERY_HIGH, subcarrier_coherence_ratio=HIGH
   - Widar/SAGE: dfs_spread_hz_mean=HIGH, amp_periodicity_autocorr=HIGH, sage_tof_spread_ns=LOW, sage_aoa_spread_deg=LOW, sage_power_ratio_top1=LOW

4. `rotation` (Continuous in-place turning — highest motion delta & active windows, narrowest DFS, high AoA spread):
   - Motion: global_rel_motion_delta=VERY_HIGH, active_window_fraction=VERY_HIGH, global_rel_trajectory_std=HIGH, max_burst_ratio=HIGH, net_shift_snr=HIGH, subcarrier_coherence_ratio=HIGH
   - Widar/SAGE: dfs_spread_hz_mean=VERY_LOW, amp_periodicity_autocorr=HIGH, sage_tof_spread_ns=HIGH, sage_aoa_spread_deg=HIGH, dfs_active_frame_fraction=LOW

5. `jump` (Brief vertical takeoff & landing — high motion/active windows, low trajectory std & coherence, returns to baseline):
   - Motion: global_rel_motion_delta=HIGH, active_window_fraction=HIGH, global_rel_trajectory_std=LOW, subcarrier_coherence_ratio=LOW, net_shift_snr=LOW, max_burst_ratio=LOW
   - Widar/SAGE: dfs_spread_hz_mean=LOW, amp_periodicity_autocorr=LOW, sage_tof_spread_ns=LOW, sage_aoa_spread_deg=HIGH, dfs_active_frame_fraction=LOW

6. `pick_up` (Two-phase bend & recover — high motion/trajectory std/coherence, low net shift, high ToF spread & active DFS):
   - Motion: global_rel_motion_delta=HIGH, active_window_fraction=HIGH, global_rel_trajectory_std=HIGH, subcarrier_coherence_ratio=HIGH, net_shift_snr=LOW, max_burst_ratio=LOW
   - Widar/SAGE: dfs_spread_hz_mean=LOW, amp_periodicity_autocorr=LOW, sage_tof_spread_ns=HIGH, sage_power_ratio_top1=HIGH, sage_aoa_spread_deg=LOW, dfs_active_frame_fraction=HIGH

7. `lie_down` (Posture drop to horizontal — low motion/active windows, highest trajectory std, coherence, ToF spread, periodicity):
   - Motion: global_rel_motion_delta=LOW, active_window_fraction=LOW, global_rel_trajectory_std=VERY_HIGH, subcarrier_coherence_ratio=VERY_HIGH, net_shift_snr=HIGH, max_burst_ratio=LOW
   - Widar/SAGE: amp_periodicity_autocorr=VERY_HIGH, sage_tof_spread_ns=VERY_HIGH, dfs_spread_hz_mean=LOW, sage_aoa_spread_deg=LOW, dfs_active_frame_fraction=LOW

8. `sit_down` (Posture drop to seated — low motion/active windows, very low burst & ToF/AoA spread, high net shift):
   - Motion: global_rel_motion_delta=LOW, active_window_fraction=LOW, global_rel_trajectory_std=HIGH, subcarrier_coherence_ratio=HIGH, net_shift_snr=HIGH, max_burst_ratio=VERY_LOW
   - Widar/SAGE: sage_tof_spread_ns=VERY_LOW, sage_aoa_spread_deg=VERY_LOW, amp_periodicity_autocorr=LOW, sage_power_ratio_top1=HIGH, dfs_spread_hz_mean=LOW

9. `stand_up` (Posture rise to standing — low motion/active windows, very high net shift, high burst, very high top-1 SAGE & active DFS):
   - Motion: global_rel_motion_delta=LOW, active_window_fraction=LOW, global_rel_trajectory_std=HIGH, subcarrier_coherence_ratio=HIGH, net_shift_snr=VERY_HIGH, max_burst_ratio=HIGH
   - Widar/SAGE: dfs_spread_hz_mean=VERY_LOW, amp_periodicity_autocorr=VERY_HIGH, sage_power_ratio_top1=VERY_HIGH, dfs_active_frame_fraction=VERY_HIGH, sage_tof_spread_ns=HIGH, sage_aoa_spread_deg=HIGH

DECISION PROCEDURE:
1. Check `global_rel_motion_delta` & `active_window_fraction`:
   - Both VERY_LOW -> `nothing` vs `wave` (use `amp_periodicity_autocorr`, `max_burst_ratio`, `sage_aoa_spread_deg`).
   - Both HIGH/VERY_HIGH -> `walk` / `rotation` (high `net_shift_snr` & `amp_periodicity_autocorr`; separate by `dfs_spread_hz_mean`, `sage_tof_spread_ns`, `sage_aoa_spread_deg`) vs `jump` / `pick_up` (low `net_shift_snr` & `amp_periodicity_autocorr`; separate by `global_rel_trajectory_std`, `subcarrier_coherence_ratio`, `sage_tof_spread_ns`, `dfs_active_frame_fraction`).
   - Both LOW (or mixed) with HIGH/VERY_HIGH `net_shift_snr` -> `sit_down` (VERY_LOW `max_burst_ratio`, `sage_tof_spread_ns`, `sage_aoa_spread_deg`) vs `lie_down` (VERY_HIGH `sage_tof_spread_ns`, `global_rel_trajectory_std`, LOW `dfs_active_frame_fraction`) vs `stand_up` (VERY_HIGH `sage_power_ratio_top1`, `dfs_active_frame_fraction`, `net_shift_snr`, HIGH `max_burst_ratio`).

CONFIDENCE CALIBRATION RULES:
- High (0.80 - 0.99): Clear match across motion, periodicity, and Widar/SAGE tokens.
- Moderate (0.55 - 0.75): Majority of tokens match, with 1-2 tokens leaning toward `runner_up`.
- Low (0.35 - 0.50): Tokens split evenly between two signatures.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "activity": "walk",
  "runner_up": "rotation",
  "confidence": 0.75,
  "reason": "Concise comparison of band-normalized tokens against the closest class signatures."
}}
""".strip()

TASK_INSTRUCTION_ACTIVITY_V11 = (
    "Exactly one person is present throughout this recording. "
    "Compare the band-normalized CSI + Widar3.0/SAGE symbolic tokens against the 9 calibrated "
    "class signatures and classify the activity. Report primary activity, runner_up, calibrated confidence, and reasoning."
)


def _norm_band_key(wifi_band: Any) -> str:
    return "2.4" if str(wifi_band).strip() == "2.4" else "5"


def build_activity_only_prompt_v11(record: dict[str, Any]) -> list[dict[str, str]]:
    band_key = _norm_band_key(record.get("wifi_band", "5"))
    v10_q = V10_QUARTILES_BY_BAND[band_key]
    widar_q = WIDAR_QUARTILES_BY_BAND[band_key]

    feats = record.get("features") or record
    nums = _extract_numeric_map(feats)
    symbolic = {
        k: _to_symbolic(nums[k], *v10_q[k])
        for k in v10_q
        if k in nums
    }

    widar = feats.get("widar_physics") or {}
    widar_symbolic = {
        k: _to_symbolic(float(widar[k]), *widar_q[k])
        for k in widar_q
        if k in widar and isinstance(widar[k], (int, float))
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
        "vel_shape_8bin": vel_shape_8bin,
        "ks_vel_8bin_mps": widar.get("ks_vel_8bin_mps"),
        "dfs_outlier_fraction": widar.get("dfs_outlier_fraction"),
        "ratio_return_to_start": ft.get("ratio_return_to_start"),
        "peak_bin_index": ft.get("peak_bin_index"),
    }
    user_content = (
        TASK_INSTRUCTION_ACTIVITY_V11
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ACTIVITY_V11},
        {"role": "user", "content": user_content},
    ]


def prompt_version_activity_v11() -> str:
    return PROMPT_VERSION_ACTIVITY_V11
