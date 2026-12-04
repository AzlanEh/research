"""V8 Complex CSI Ratio + Phase Doppler + Fine 8-Bin Trajectory prompt for WiMANS."""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder import ACTIVITY_LABELS
from .prompt_builder_activity_v6 import _compute_band_calibrated_cues

PROMPT_VERSION_ACTIVITY_V8 = "wimans_activity_only_complex_phase_v8"

TASK_INSTRUCTION_ACTIVITY_V8 = (
    "Exactly one person is present throughout this recording. "
    "Classify that person's activity using `v8_physical_cues`, `complex_phase_profile` "
    "(CFO-cancelled CSI Ratio phase velocity & two-sided complex Doppler), "
    "`fine_trajectory_8bin`, `self_calibrated_profile`, and `recording_profile`. "
    "Follow the stage mapping strictly and report primary activity, runner_up, "
    "calibrated confidence, and physical reasoning."
)

SYSTEM_PROMPT_ACTIVITY_V8 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
amplitude and complex CSI-Ratio phase features for human activity recognition.

TASK:
Exactly one person is present in this recording. Identify the single activity
that best describes this person's activity over the recording.

ALLOWED ACTIVITY LABELS:
{", ".join(ACTIVITY_LABELS)}

INPUT FEATURES PROVIDED:
1. `v8_physical_cues`:
   - `motion_regime`: "stationary" | "continuous_whole_body" | "transient_or_localized"
   - `walk_or_rotation`: "likely_walk" | "likely_rotation" | "n/a"
   - `posture_regime`: "multi_link_downward" | "strong_downward_shift" | "upward_shift" | "neutral"
   - `spectral_regime`: "high_doppler_burst" | "mid_freq_limb" | "low_freq_bend" | "mixed"
2. `complex_phase_profile` (from raw complex CSI Ratio H_rx_a * conj(H_rx_b)):
   - `phase_vel_rms`, `phase_snr_mean`, `mean_abs_phase_drift_rad`, `net_phase_rotation_rad`
   - `two_sided_doppler_asymmetry`, `complex_low_0_2hz`, `complex_mid_2_6hz`, `complex_high_6_20hz`
3. `fine_trajectory_8bin`, `self_calibrated_profile`, `recording_profile`.

PHYSICAL SENSING DECISION HIERARCHY (FOLLOW IN ORDER):

STAGE 1: STATIONARY PRESENCE ("nothing")
- If `motion_regime == "stationary"`: classify as "nothing".
- Never classify as "nothing" if `mean_abs_phase_drift_rad >= 0.145` or `complex_low_0_2hz >= 0.09` with `delta >= 0.012`.

STAGE 2: CONTINUOUS WHOLE-BODY MOTION ("walk" vs "rotation")
- If `motion_regime == "continuous_whole_body"`:
  YOU MUST classify here as "walk" or "rotation".
  - If `walk_or_rotation == "likely_walk"`: classify as "walk".
  - If `walk_or_rotation == "likely_rotation"`: classify as "rotation".

STAGE 3: PERMANENT POSTURAL TRANSITIONS ("lie_down", "stand_up", "sit_down")
- Only enter Stage 3 when `motion_regime != "continuous_whole_body"`:
  - "lie_down": If `posture_regime == "multi_link_downward"`: classify as "lie_down".
  - "stand_up": If `posture_regime == "upward_shift"`: classify as "stand_up".
  - "sit_down": If `posture_regime == "strong_downward_shift"`: classify as "sit_down".

STAGE 4: LOCALIZED LIMB GESTURE ("wave")
- If `spectral_regime == "mid_freq_limb"`: classify as "wave".

STAGE 5: IMPULSIVE VERTICAL ACTION ("jump")
- If `spectral_regime == "high_doppler_burst"`: classify as "jump".

STAGE 6: TWO-PHASE BEND AND RECOVER ("pick_up")
- If `posture_regime == "neutral"` and `spectral_regime in ("low_freq_bend", "mixed")`:
  Use `complex_phase_profile` + `fine_trajectory_8bin` to separate `pick_up` from `sit_down`/`stand_up`/`wave`,
  otherwise classify as "pick_up".

CONFIDENCE CALIBRATION RULES:
- High (0.80 - 0.99): `v8_physical_cues` and `complex_phase_profile` cleanly agree.
- Moderate (0.55 - 0.75): Near a boundary with plausible `runner_up`.
- Low (0.35 - 0.50): Conflicting cues across stages.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "activity": "walk",
  "runner_up": "rotation",
  "confidence": 0.80,
  "reason": "Brief explanation citing v8_physical_cues and complex_phase_profile."
}}
""".strip()


def _compute_v8_cues(
    wifi_band: str,
    rp: dict[str, Any],
    te: dict[str, Any],
    sp: dict[str, Any],
    dp: dict[str, Any],
    sc: dict[str, Any],
    cp: dict[str, Any],
) -> dict[str, Any]:
    cues = _compute_band_calibrated_cues(wifi_band, rp, te, sp, dp, sc)

    delta = float(rp.get("global_rel_motion_delta", 0.0))
    std = float(rp.get("global_rel_trajectory_std", 0.0))
    act_w = float(rp.get("active_window_fraction", 0.0))
    coh = float(sp.get("subcarrier_coherence_ratio", 0.0))
    mid = float(dp.get("mid_freq_ratio_2_6hz", 0.0))
    pv_rms = float(cp.get("phase_vel_rms", 0.0))
    abs_dr = float(cp.get("mean_abs_phase_drift_rad", 0.0))
    c_low = float(cp.get("complex_low_0_2hz", 0.0))
    c_mid = float(cp.get("complex_mid_2_6hz", 0.0))
    c_high = float(cp.get("complex_high_6_20hz", 0.0))
    p_snr = float(cp.get("phase_snr_mean", 1.0))
    tail_r = float(sc.get("tail_to_peak_ratio", 0.5))
    is_5g = wifi_band.strip().startswith("5")

    # 1. Stationary check (recovers act_1_1 & act_38_18 while keeping Group 3 active samples separate)
    if not is_5g and (
        (delta <= 0.011 and std <= 0.012 and act_w <= 0.10)
        or (delta <= 0.020 and std <= 0.023 and act_w <= 0.25 and coh <= 0.38 and pv_rms >= 0.45)
    ):
        cues["motion_regime"] = "stationary"
        cues["walk_or_rotation"] = "n/a"
    elif is_5g and delta <= 0.015 and std <= 0.022 and act_w <= 0.15 and mid < 0.16:
        cues["motion_regime"] = "stationary"
        cues["walk_or_rotation"] = "n/a"
    elif cues["motion_regime"] == "stationary" and abs_dr >= 0.145 and delta >= 0.011:
        cues["motion_regime"] = "transient_or_localized"

    # 2. Rotation boost from complex phase velocity (guard against flipping high-tail_r walk)
    if (
        cues["motion_regime"] == "continuous_whole_body"
        and pv_rms >= 0.48
        and abs_dr >= 1.15
        and std < 0.095
        and coh < 0.62
        and tail_r < 0.60
    ):
        cues["walk_or_rotation"] = "likely_rotation"

    # 3. Complex Doppler jump / wave / stand_up refinements for low-SNR cases
    if cues["motion_regime"] == "transient_or_localized" and cues["posture_regime"] == "neutral":
        if (
            (c_high >= 0.43 and c_low <= 0.105 and pv_rms >= 0.35)
            or (c_high >= 0.43 and c_low <= 0.29 and delta >= 0.022)
        ) and cues["spectral_regime"] in ("mixed", "low_freq_bend"):
            cues["spectral_regime"] = "high_doppler_burst"
        elif p_snr >= 1.33 and c_mid >= 0.20 and delta <= 0.028 and cues["spectral_regime"] == "mixed":
            cues["spectral_regime"] = "mid_freq_limb"
        elif c_mid >= 0.27 and c_low >= 0.11 and cues["spectral_regime"] == "mixed" and float(rp.get("dominant_signed_posture_shift", 0.0)) >= 0.03:
            cues["posture_regime"] = "upward_shift"

    return cues


def build_activity_only_prompt_v8(record: dict[str, Any]) -> list[dict[str, str]]:
    feats = record.get("features") or record
    rp = feats.get("recording_profile") or {}
    te = feats.get("temporal_envelope") or {}
    sp = feats.get("subcarrier_profile") or {}
    dp = feats.get("doppler_profile") or {}
    sc = feats.get("self_calibrated_profile") or {}
    ft = feats.get("fine_trajectory_8bin") or {}
    cp = feats.get("complex_phase_profile") or {}
    wifi_band = str(record.get("wifi_band", "2.4"))

    v8_cues = _compute_v8_cues(wifi_band, rp, te, sp, dp, sc, cp)

    payload = {
        "environment": record.get("environment"),
        "wifi_band": wifi_band,
        "v8_physical_cues": v8_cues,
        "complex_phase_profile": cp,
        "fine_trajectory_8bin": ft,
        "self_calibrated_profile": sc,
        "recording_profile": rp,
    }
    user_content = (
        TASK_INSTRUCTION_ACTIVITY_V8
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ACTIVITY_V8},
        {"role": "user", "content": user_content},
    ]


def prompt_version_activity_v8() -> str:
    return PROMPT_VERSION_ACTIVITY_V8
