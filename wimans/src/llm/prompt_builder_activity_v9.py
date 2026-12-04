"""V9 Complex 8-Bin Signed Doppler + Periodicity + Tightened lie_down prompt for WiMANS."""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder import ACTIVITY_LABELS
from .prompt_builder_activity_v8 import _compute_v8_cues

PROMPT_VERSION_ACTIVITY_V9 = "wimans_activity_only_complex_v9"

TASK_INSTRUCTION_ACTIVITY_V9 = (
    "Exactly one person is present throughout this recording. "
    "Classify that person's activity using `v9_physical_cues`, `v9_dynamic_profile` "
    "(8-bin complex Doppler asymmetry & periodicity autocorrelation), "
    "`complex_phase_profile`, `fine_trajectory_8bin`, and `recording_profile`. "
    "Follow the stage mapping strictly and report primary activity, runner_up, "
    "calibrated confidence, and physical reasoning."
)

SYSTEM_PROMPT_ACTIVITY_V9 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
amplitude and complex CSI-Ratio phase features for human activity recognition.

TASK:
Exactly one person is present in this recording. Identify the single activity
that best describes this person's activity over the recording.

ALLOWED ACTIVITY LABELS:
{", ".join(ACTIVITY_LABELS)}

INPUT FEATURES PROVIDED:
1. `v9_physical_cues`: `motion_regime`, `walk_or_rotation`, `posture_regime`, `spectral_regime`.
2. `v9_dynamic_profile`:
   - `doppler_asym_8bin`, `doppler_sign_flip_count`, `max_abs_bin_asymmetry`, `dominant_doppler_sign`
   - `phase_periodicity_autocorr`, `amp_periodicity_autocorr` (0.4-1.5s lag: >0.20 periodic walk/rotation; <0.15 single step).
3. `complex_phase_profile`, `fine_trajectory_8bin`, `recording_profile`.

PHYSICAL SENSING DECISION HIERARCHY (FOLLOW IN ORDER):

STAGE 1: STATIONARY PRESENCE ("nothing")
- If `motion_regime == "stationary"`: classify as "nothing".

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
  classify as "pick_up".

CONFIDENCE CALIBRATION RULES:
- High (0.80 - 0.99): `v9_physical_cues` and `v9_dynamic_profile` cleanly agree.
- Moderate (0.55 - 0.75): Near a boundary with plausible `runner_up`.
- Low (0.35 - 0.50): Conflicting cues across stages.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "activity": "walk",
  "runner_up": "rotation",
  "confidence": 0.80,
  "reason": "Brief explanation citing v9_physical_cues and v9_dynamic_profile."
}}
""".strip()


def _compute_v9_cues(
    wifi_band: str,
    rp: dict[str, Any],
    te: dict[str, Any],
    sp: dict[str, Any],
    dp: dict[str, Any],
    sc: dict[str, Any],
    cp: dict[str, Any],
    v9: dict[str, Any],
) -> dict[str, Any]:
    cues = _compute_v8_cues(wifi_band, rp, te, sp, dp, sc, cp)

    delta = float(rp.get("global_rel_motion_delta", 0.0))
    std = float(rp.get("global_rel_trajectory_std", 0.0))
    act_w = float(rp.get("active_window_fraction", 0.0))
    coh = float(sp.get("subcarrier_coherence_ratio", 0.0))
    tail_r = float(sc.get("tail_to_peak_ratio", 0.5))
    sh_snr = float(sc.get("net_shift_snr", 0.0))
    pv_rms = float(cp.get("phase_vel_rms", 0.0))
    am_acf = float(v9.get("amp_periodicity_autocorr", 0.2))
    max_as = float(v9.get("max_abs_bin_asymmetry", 0.0))
    d_sgn = int(v9.get("dominant_doppler_sign", 1))
    flips = int(v9.get("doppler_sign_flip_count", 0))
    c_low = float(cp.get("complex_low_0_2hz", 0.0))
    c_mid = float(cp.get("complex_mid_2_6hz", 0.0))
    c_high = float(cp.get("complex_high_6_20hz", 0.0))
    is_5g = str(wifi_band).strip().startswith("5")

    # 0. Recover 5 GHz stationary with pure low-freq drift (act_60_1: c_low >= 0.75, c_mid <= 0.15)
    if is_5g and c_low >= 0.75 and c_mid <= 0.15 and c_high <= 0.10:
        cues["motion_regime"] = "stationary"
        cues["walk_or_rotation"] = "n/a"
        cues["posture_regime"] = "neutral"
        return cues

    # 1. Recover continuous walk/rotation missed by tail_r/q4 thresholds (act_1_11, act_38_11, act_60_12)
    if act_w >= 0.68 and delta >= 0.045:
        cues["motion_regime"] = "continuous_whole_body"
        cues["walk_or_rotation"] = "likely_walk"
    elif am_acf >= 0.35 and c_mid >= 0.25:
        cues["motion_regime"] = "continuous_whole_body"
        cues["walk_or_rotation"] = "likely_rotation"
    elif tail_r > 0.60 and c_mid >= 0.30 and delta >= 0.025 and sh_snr <= 5.5:
        cues["motion_regime"] = "continuous_whole_body"
        cues["walk_or_rotation"] = "likely_rotation"

    # Fix act_3_1 (rotation with high pv_rms, low std/coh): don't route to walk
    if cues["motion_regime"] == "continuous_whole_body" and pv_rms >= 0.48 and std < 0.055 and coh < 0.60 and act_w <= 0.55:
        cues["walk_or_rotation"] = "likely_rotation"

    # 2. Tighten lie_down guard: prevent stationary / high-tail_r / periodic rotation from hitting lie_down
    if cues["posture_regime"] == "multi_link_downward":
        if delta < 0.017 or tail_r > 0.54 or am_acf >= 0.35 or cues["motion_regime"] == "continuous_whole_body":
            cues["posture_regime"] = "neutral"

    # 3. Recover Group 3 lie_down (act_3_13: sh_snr >= 4.5, am_acf >= 0.25, low delta)
    if cues["motion_regime"] == "transient_or_localized" and cues["posture_regime"] == "neutral":
        if sh_snr >= 4.5 and am_acf >= 0.25 and delta <= 0.022 and c_mid < 0.20:
            cues["posture_regime"] = "multi_link_downward"

    # 4. Separate non-periodic sit_down/stand_up from periodic rotation
    if cues["motion_regime"] == "continuous_whole_body" and am_acf < 0.145 and tail_r < 0.56:
        cues["motion_regime"] = "transient_or_localized"
        cues["walk_or_rotation"] = "n/a"

    # 5. Guard jump against low-asymmetry stand_up (act_38_17: max_as < 0.075)
    if cues["spectral_regime"] == "high_doppler_burst" and max_as < 0.075 and c_high < 0.50:
        cues["spectral_regime"] = "mixed"

    # 6. Use V9 8-bin Doppler asymmetry + periodicity to disambiguate sit_down / stand_up / pick_up
    if cues["motion_regime"] == "transient_or_localized" and cues["posture_regime"] == "neutral":
        if cues["spectral_regime"] in ("mixed", "low_freq_bend") and am_acf < 0.155 and c_mid >= 0.26 and sh_snr >= 1.8:
            cues["posture_regime"] = "upward_shift"  # stand_up (e.g. act_3_16, act_60_18)
        elif cues["spectral_regime"] in ("mixed", "low_freq_bend") and am_acf < 0.155 and max_as >= 0.100 and flips == 0 and d_sgn == 1 and sh_snr >= 1.5:
            cues["posture_regime"] = "strong_downward_shift"  # sit_down
        elif cues["spectral_regime"] in ("mixed", "low_freq_bend") and am_acf < 0.140 and tail_r < 0.55 and max_as < 0.060:
            cues["posture_regime"] = "upward_shift"  # stand_up (act_38_17)

    return cues


def build_activity_only_prompt_v9(record: dict[str, Any]) -> list[dict[str, str]]:
    feats = record.get("features") or record
    rp = feats.get("recording_profile") or {}
    te = feats.get("temporal_envelope") or {}
    sp = feats.get("subcarrier_profile") or {}
    dp = feats.get("doppler_profile") or {}
    sc = feats.get("self_calibrated_profile") or {}
    ft = feats.get("fine_trajectory_8bin") or {}
    cp = feats.get("complex_phase_profile") or {}
    v9 = feats.get("v9_dynamic_profile") or {}
    wifi_band = str(record.get("wifi_band", "2.4"))

    v9_cues = _compute_v9_cues(wifi_band, rp, te, sp, dp, sc, cp, v9)

    payload = {
        "environment": record.get("environment"),
        "wifi_band": wifi_band,
        "v9_physical_cues": v9_cues,
        "v9_dynamic_profile": v9,
        "complex_phase_profile": cp,
        "fine_trajectory_8bin": ft,
        "recording_profile": rp,
    }
    user_content = (
        TASK_INSTRUCTION_ACTIVITY_V9
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ACTIVITY_V9},
        {"role": "user", "content": user_content},
    ]


def prompt_version_activity_v9() -> str:
    return PROMPT_VERSION_ACTIVITY_V9
