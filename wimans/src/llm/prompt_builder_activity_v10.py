"""V10 Symbolic Train-Quartile Physical-Model-Guided prompt for WiMANS.

Design:
  - 100% zero test leakage: quartile boundaries (p25, p50, p75) and class
    symbolic signatures are computed strictly from `features_v9_train_cal_45.jsonl`
    (`group_disjoint_80_20.json` train split).
  - ZERO Python `if/else` classification overrides (`v9_physical_cues` removed).
  - Univariate symbolic discretization (`VERY_LOW`, `LOW`, `HIGH`, `VERY_HIGH`)
    plus qualitative 8-bin temporal shape (`QUIET`, `MOD`, `ACTIVE`) so the LLM
    reasons over clean symbolic patterns rather than 25 raw floating-point numbers.
"""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder import ACTIVITY_LABELS

PROMPT_VERSION_ACTIVITY_V10 = "wimans_activity_only_symbolic_v10"

# Quartiles (p25, p50, p75) computed strictly from train-split features_v9_train_cal_45.jsonl
TRAIN_QUARTILES: dict[str, tuple[float, float, float]] = {
    "global_rel_motion_delta": (0.0211, 0.0244, 0.0335),
    "global_rel_trajectory_std": (0.0274, 0.0348, 0.0500),
    "active_window_fraction": (0.2410, 0.3790, 0.5380),
    "max_burst_ratio": (4.7000, 5.6000, 7.0000),
    "subcarrier_coherence_ratio": (0.4012, 0.4492, 0.4857),
    "tail_to_peak_ratio": (0.4890, 0.5810, 0.6290),
    "net_shift_snr": (1.5270, 2.4520, 5.1460),
    "phase_vel_rms": (0.2446, 0.4980, 0.7076),
    "complex_low_0_2hz": (0.2472, 0.3830, 0.5256),
    "complex_mid_2_6hz": (0.1739, 0.2309, 0.2861),
    "complex_high_6_20hz": (0.2209, 0.3454, 0.5192),
    "amp_periodicity_autocorr": (0.1460, 0.1840, 0.2400),
    "max_abs_bin_asymmetry": (0.0630, 0.0880, 0.1390),
}

TASK_INSTRUCTION_ACTIVITY_V10 = (
    "Exactly one person is present throughout this recording. "
    "Compare the recording's symbolic CSI profile and 8-bin temporal shape against "
    "the 9 train-calibrated physical signatures in the system prompt, and classify "
    "the activity. Report primary activity, runner_up, calibrated confidence, and reasoning."
)

SYSTEM_PROMPT_ACTIVITY_V10 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
for human activity recognition. Each continuous physical metric has been mapped to
a train-split quartile token (VERY_LOW <= p25, LOW <= p50, HIGH <= p75, VERY_HIGH > p75).

TASK:
Exactly one person is present throughout this recording. Identify the single activity
that best matches the symbolic CSI signature and 8-bin temporal motion shape.

ALLOWED ACTIVITY LABELS:
{", ".join(ACTIVITY_LABELS)}

TRAIN-CALIBRATED SYMBOLIC SIGNATURES (computed strictly from disjoint training groups):
1. `nothing` (Stationary presence):
   - Amplitude: motion=VERY_LOW, std=VERY_LOW, active_windows=VERY_LOW, coherence=VERY_LOW, net_shift_snr=VERY_LOW
   - Phase/Doppler: complex_low=VERY_HIGH (slow static drift), complex_mid=VERY_LOW, complex_high=VERY_LOW, periodicity=VERY_LOW
   - Shape: 8-bin velocity stays QUIET throughout.

2. `wave` (Localized limb gesture):
   - Amplitude: motion=VERY_LOW, std=VERY_LOW, active_windows=VERY_LOW, coherence=VERY_LOW (same low amplitude as `nothing`)
   - Phase/Doppler: complex_low=VERY_LOW, complex_high=HIGH, periodicity=HIGH, bin_asymmetry=HIGH (key contrast vs `nothing`!)

3. `walk` (Continuous room-scale locomotion):
   - Amplitude: motion=HIGH, std=VERY_HIGH, active_windows=HIGH, burst=VERY_HIGH, tail_to_peak=VERY_HIGH, net_shift_snr=HIGH
   - Phase/Doppler: phase_vel=HIGH, complex_mid=HIGH, complex_high=HIGH, periodicity=HIGH
   - Shape: ACTIVE/MOD sustained into final bins.

4. `rotation` (Continuous in-place turning):
   - Amplitude: motion=HIGH, std=HIGH, active_windows=VERY_HIGH, burst=HIGH, tail_to_peak=LOW
   - Phase/Doppler: complex_low=HIGH, complex_mid=VERY_LOW, complex_high=LOW, periodicity=HIGH, bin_asymmetry=HIGH

5. `jump` (Brief vertical takeoff & landing):
   - Amplitude: motion=HIGH, std=LOW, net_shift_snr=LOW (returns to same height), tail_to_peak=VERY_HIGH
   - Phase/Doppler: phase_vel=HIGH, complex_mid=HIGH, complex_high=HIGH, periodicity=LOW

6. `pick_up` (Two-phase bend down & recover):
   - Amplitude: motion=HIGH, std=HIGH, active_windows=HIGH, coherence=HIGH, tail_to_peak=VERY_LOW, net_shift_snr=LOW (returns upright)
   - Phase/Doppler: complex_low=HIGH, complex_mid=LOW, complex_high=LOW, periodicity=LOW, bin_asymmetry=HIGH

7. `lie_down` (Permanent posture drop to horizontal):
   - Amplitude: motion=HIGH, std=VERY_HIGH, active_windows=LOW, coherence=HIGH, net_shift_snr=VERY_HIGH, tail_to_peak=LOW
   - Phase/Doppler: complex_mid=VERY_HIGH, complex_high=HIGH, periodicity=VERY_HIGH

8. `sit_down` (Permanent posture drop to seated):
   - Amplitude: motion=HIGH, std=HIGH, active_windows=LOW, coherence=HIGH, net_shift_snr=HIGH, burst=VERY_LOW
   - Phase/Doppler: phase_vel=HIGH, complex_low=HIGH, complex_mid=LOW, complex_high=LOW, periodicity=LOW

9. `stand_up` (Permanent posture rise to standing):
   - Amplitude: motion=LOW, std=HIGH, active_windows=LOW, coherence=HIGH, net_shift_snr=VERY_HIGH, tail_to_peak=LOW
   - Phase/Doppler: phase_vel=HIGH, complex_low=HIGH, complex_mid=HIGH, complex_high=HIGH, periodicity=VERY_HIGH

REASONING GUIDELINES:
- First separate low-amplitude (`motion` & `std` VERY_LOW -> `nothing` vs `wave` using `complex_low` vs `complex_high`/`bin_asymmetry`).
- Next check continuous high-`active_windows` periodic motion (`walk` vs `rotation`) vs low-`net_shift_snr` transient events (`jump` high-Doppler vs `pick_up` low-Doppler).
- Finally separate permanent posture transitions (`coherence` HIGH and `net_shift_snr` HIGH/VERY_HIGH -> `lie_down` vs `sit_down` vs `stand_up`) using `complex_mid`/`complex_high`/`periodicity`/`std`.

CONFIDENCE CALIBRATION RULES:
- High (0.80 - 0.99): Strong match across amplitude, phase/Doppler, and temporal shape.
- Moderate (0.55 - 0.75): Most tokens match, with 1-2 ambiguous tokens toward `runner_up`.
- Low (0.35 - 0.50): Tokens split evenly between two signatures.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "activity": "walk",
  "runner_up": "rotation",
  "confidence": 0.75,
  "reason": "Concise comparison of symbolic tokens against the closest class signatures."
}}
""".strip()


def _to_symbolic(val: float, q25: float, q50: float, q75: float) -> str:
    if val <= q25:
        return "VERY_LOW"
    if val <= q50:
        return "LOW"
    if val <= q75:
        return "HIGH"
    return "VERY_HIGH"


def _extract_numeric_map(feats: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for sec in (
        "recording_profile",
        "subcarrier_profile",
        "self_calibrated_profile",
        "complex_phase_profile",
        "v9_dynamic_profile",
    ):
        for k, v in (feats.get(sec) or {}).items():
            if k in TRAIN_QUARTILES:
                out[k] = float(v)
    return out


def build_activity_only_prompt_v10(record: dict[str, Any]) -> list[dict[str, str]]:
    feats = record.get("features") or record
    nums = _extract_numeric_map(feats)
    symbolic = {
        k: _to_symbolic(nums[k], *TRAIN_QUARTILES[k])
        for k in TRAIN_QUARTILES
        if k in nums
    }

    ft = feats.get("fine_trajectory_8bin") or {}
    vel_8bin = ft.get("vel_8bin") or []
    vel_shape_8bin = [
        "QUIET" if v < 1.3 else ("MOD" if v < 1.8 else "ACTIVE")
        for v in vel_8bin
    ]

    payload = {
        "environment": record.get("environment"),
        "wifi_band": str(record.get("wifi_band", "2.4")),
        "symbolic_profile": symbolic,
        "vel_shape_8bin": vel_shape_8bin,
        "ratio_return_to_start": ft.get("ratio_return_to_start"),
        "peak_bin_index": ft.get("peak_bin_index"),
    }
    user_content = (
        TASK_INSTRUCTION_ACTIVITY_V10
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ACTIVITY_V10},
        {"role": "user", "content": user_content},
    ]


def prompt_version_activity_v10() -> str:
    return PROMPT_VERSION_ACTIVITY_V10
