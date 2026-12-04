"""V6 Band-Aware & Self-Calibrated Physical-Model-Guided prompt for WiMANS.

Uses band-aware normalization (2.4 GHz vs 5 GHz have fundamentally different
ambient noise floors, coherence baselines, and Doppler ratios) plus
self-calibrated within-recording ratios (`net_shift_snr`, `tail_to_peak_ratio`,
`peak_snr_50ms`) that generalize across unseen rooms and groups.
"""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder import ACTIVITY_LABELS

PROMPT_VERSION_ACTIVITY_V6 = "wimans_activity_only_self_calibrated_v6"

TASK_INSTRUCTION_ACTIVITY_V6 = (
    "Exactly one person is present throughout this recording. "
    "Classify that person's activity using `band_calibrated_cues`, `self_calibrated_profile`, "
    "`recording_profile`, `temporal_envelope`, and `spectral_cues`. Follow the stage mapping "
    "strictly, and report primary activity, runner_up, calibrated confidence, and reasoning."
)

SYSTEM_PROMPT_ACTIVITY_V6 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
features for human activity recognition, grounded in wireless multipath propagation physics.

TASK:
Exactly one person is present in this recording. Identify the single activity
that best describes this person's activity over the recording.
Do not perform person-presence detection or estimate the number of people.

ALLOWED ACTIVITY LABELS:
{", ".join(ACTIVITY_LABELS)}

INPUT FEATURES PROVIDED:
1. `band_calibrated_cues` (pre-evaluated band-aware & self-calibrated checks):
   - `motion_regime`: "stationary" | "continuous_whole_body" | "transient_or_localized"
   - `walk_or_rotation`: "likely_walk" | "likely_rotation" | "n/a"
   - `posture_regime`: "multi_link_downward" | "strong_downward_shift" | "upward_shift" | "neutral"
   - `spectral_regime`: "high_doppler_burst" | "mid_freq_limb" | "low_freq_bend" | "mixed"
2. `self_calibrated_profile`: `net_shift_snr`, `tail_to_peak_ratio`, `peak_snr_50ms`, `noise_floor_vel_50ms`.
3. `recording_profile`, `temporal_envelope`, `spectral_cues`.

PHYSICAL SENSING DECISION HIERARCHY (FOLLOW IN ORDER):

STAGE 1: STATIONARY PRESENCE ("nothing")
- If `motion_regime == "stationary"`: classify as "nothing".

STAGE 2: CONTINUOUS WHOLE-BODY MOTION ("walk" vs "rotation")
- If `motion_regime == "continuous_whole_body"`:
  YOU MUST classify here as "walk" or "rotation". NEVER choose posture transitions or `pick_up`!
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
- If `posture_regime == "neutral"` and `spectral_regime in ("low_freq_bend", "mixed")`
  (especially when `net_shift_snr < 2.5` and `max_burst_ratio >= 4.8`):
  classify as "pick_up".
- Use `tail_to_peak_ratio < 0.45` with negative shift as a tie-breaker toward `lie_down`/`sit_down` rather than `pick_up`.

CONFIDENCE CALIBRATION RULES:
- High (0.80 - 0.99): `band_calibrated_cues` cleanly map to one stage.
- Moderate (0.55 - 0.75): Near a boundary or mixed cues with plausible `runner_up`.
- Low (0.35 - 0.50): Conflicting cues across stages.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "activity": "walk",
  "runner_up": "rotation",
  "confidence": 0.78,
  "reason": "Brief explanation citing band_calibrated_cues and self_calibrated_profile."
}}
""".strip()


def _compute_band_calibrated_cues(
    wifi_band: str,
    rp: dict[str, Any],
    te: dict[str, Any],
    sp: dict[str, Any],
    dp: dict[str, Any],
    sc: dict[str, Any],
) -> dict[str, Any]:
    """Derive band-aware (2.4 vs 5 GHz) and self-calibrated physical regime cues."""
    is_5g = str(wifi_band).strip().startswith("5")
    delta = float(rp.get("global_rel_motion_delta", 0.0))
    std = float(rp.get("global_rel_trajectory_std", 0.0))
    dom_sh = float(rp.get("dominant_signed_posture_shift", 0.0))
    m_sh = float(rp.get("mean_signed_posture_shift", 0.0))
    burst = float(rp.get("max_burst_ratio", 0.0))
    act_w = float(rp.get("active_window_fraction", 0.0))
    ret_r = float(rp.get("mid_to_edge_return_ratio", 1.0))
    el_sh = float(rp.get("elevation_ratio_shift", 0.0))
    q4_delta = [float(v) for v in (te.get("window_delta_q4") or [0.0, 0.0, 0.0, 0.0])]
    coh = float(sp.get("subcarrier_coherence_ratio", 0.0))
    pca1 = float(sp.get("top_pca_variance_ratio", 0.0))
    mid = float(dp.get("mid_freq_ratio_2_6hz", 0.0))
    h2l = float(dp.get("high_to_low_doppler_ratio", 0.0))
    tail_r = float(sc.get("tail_to_peak_ratio", 0.5))
    sh_snr = float(sc.get("net_shift_snr", 0.0))
    nf50 = float(sc.get("noise_floor_vel_50ms", 0.0))

    # 1. Motion regime (band-aware stationary check + cross-group continuous walk check)
    if is_5g:
        is_stationary = delta <= 0.014 and std <= 0.025 and act_w <= 0.15 and mid < 0.15
    else:
        is_stationary = (delta <= 0.011 and std <= 0.012 and act_w <= 0.10) or (
            delta <= 0.020 and std <= 0.024 and act_w <= 0.25 and coh <= 0.38 and burst < 6.0 and nf50 <= 0.060
        )

    continuous_all_q = act_w >= 0.65 and min(q4_delta) >= 0.025
    is_continuous = (
        continuous_all_q
        or (act_w >= 0.55 and delta >= 0.026 and tail_r >= 0.60)
        or (tail_r >= 0.60 and nf50 >= 0.064 and sh_snr <= 3.5 and delta >= 0.022)
        or (act_w >= 0.62 and delta >= 0.036 and sum(1 for v in q4_delta if v >= 0.028) >= 3)
    )

    if is_stationary:
        motion_regime = "stationary"
    elif is_continuous:
        motion_regime = "continuous_whole_body"
    else:
        motion_regime = "transient_or_localized"

    if motion_regime == "continuous_whole_body":
        if tail_r >= 0.60 and (nf50 >= 0.064 or std >= 0.060 or delta >= 0.032):
            walk_or_rotation = "likely_walk"
        elif is_5g:
            walk_or_rotation = "likely_walk" if (std >= 0.060 or pca1 >= 0.34 or delta >= 0.042) else "likely_rotation"
        else:
            walk_or_rotation = "likely_walk" if (std >= 0.080 or coh >= 0.62 or max(q4_delta[2], q4_delta[3]) >= 0.070) else "likely_rotation"
    else:
        walk_or_rotation = "n/a"

    # 2. Posture regime (uses self-calibrated tail_to_peak_ratio + net_shift_snr; handles sign flips across rooms/5GHz)
    if not is_continuous and (
        (m_sh <= -0.020 and dom_sh <= -0.050 and act_w <= 0.65 and ret_r >= 0.50 and el_sh > -0.25)
        or (m_sh < 0.0 and sh_snr >= 3.5 and tail_r <= 0.42)
    ):
        posture_regime = "multi_link_downward"
    elif not is_continuous and ((dom_sh >= 0.11 and m_sh >= 0.015 and tail_r <= 0.45) or (dom_sh >= 0.15 or el_sh >= 0.25) and m_sh > 0.0):
        posture_regime = "upward_shift"
    elif not is_continuous and ((dom_sh <= -0.15 or el_sh <= -0.25) or (tail_r <= 0.48 and sh_snr >= 2.5 and abs(dom_sh) >= 0.05)):
        posture_regime = "strong_downward_shift"
    else:
        posture_regime = "neutral"

    # 3. Spectral regime (band-aware jump vs wave vs pick_up)
    if is_5g:
        is_wave = delta <= 0.028 and act_w <= 0.45 and mid >= 0.18 and mid < 0.35 and posture_regime == "neutral" and burst < 5.5
        is_jump = mid >= 0.33 and posture_regime == "neutral" and act_w <= 0.62
    else:
        is_wave = (mid >= 0.30 and coh <= 0.46) or (burst < 4.5 and delta <= 0.032 and act_w <= 0.55 and posture_regime == "neutral")
        is_jump = h2l >= 2.0 and mid < 0.30 and posture_regime == "neutral" and burst >= 4.4 and coh >= 0.40

    if is_wave:
        spectral_regime = "mid_freq_limb"
    elif is_jump:
        spectral_regime = "high_doppler_burst"
    elif sh_snr < 2.5 and burst >= 4.8:
        spectral_regime = "low_freq_bend"
    else:
        spectral_regime = "mixed"

    return {
        "motion_regime": motion_regime,
        "walk_or_rotation": walk_or_rotation,
        "posture_regime": posture_regime,
        "spectral_regime": spectral_regime,
    }


def build_activity_only_prompt_v6(record: dict[str, Any]) -> list[dict[str, str]]:
    feats = record.get("features") or record
    rp = feats.get("recording_profile") or {}
    te = feats.get("temporal_envelope") or {}
    sp = feats.get("subcarrier_profile") or {}
    dp = feats.get("doppler_profile") or {}
    sc = feats.get("self_calibrated_profile") or {}
    wifi_band = str(record.get("wifi_band", "2.4"))

    spectral_cues = {
        "subcarrier_coherence_ratio": sp.get("subcarrier_coherence_ratio"),
        "mid_freq_ratio_2_6hz": dp.get("mid_freq_ratio_2_6hz"),
        "high_to_low_doppler_ratio": dp.get("high_to_low_doppler_ratio"),
    }
    band_calibrated_cues = _compute_band_calibrated_cues(wifi_band, rp, te, sp, dp, sc)

    payload = {
        "environment": record.get("environment"),
        "wifi_band": wifi_band,
        "band_calibrated_cues": band_calibrated_cues,
        "self_calibrated_profile": sc,
        "recording_profile": rp,
        "temporal_envelope": te,
        "spectral_cues": spectral_cues,
    }
    user_content = (
        TASK_INSTRUCTION_ACTIVITY_V6
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ACTIVITY_V6},
        {"role": "user", "content": user_content},
    ]


def prompt_version_activity_v6() -> str:
    return PROMPT_VERSION_ACTIVITY_V6
