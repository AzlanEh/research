"""V7 Fine 8-Bin Trajectory & Band-Calibrated Physical-Model-Guided prompt for WiMANS."""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder import ACTIVITY_LABELS
from .prompt_builder_activity_v6 import _compute_band_calibrated_cues

PROMPT_VERSION_ACTIVITY_V7 = "wimans_activity_only_fine_8bin_v7"

TASK_INSTRUCTION_ACTIVITY_V7 = (
    "Exactly one person is present throughout this recording. "
    "Classify that person's activity using `band_calibrated_cues`, `fine_trajectory_8bin` "
    "(8 x ~350ms bins of velocity SNR and cross-antenna log-ratio), `self_calibrated_profile`, "
    "`recording_profile`, and `spectral_cues`. Report primary activity, runner_up, calibrated "
    "confidence, and physical reasoning."
)

SYSTEM_PROMPT_ACTIVITY_V7 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
features for human activity recognition, grounded in wireless multipath propagation physics.

TASK:
Exactly one person is present in this recording. Identify the single activity
that best describes this person's activity over the recording.
Do not perform person-presence detection or estimate the number of people.

ALLOWED ACTIVITY LABELS:
{", ".join(ACTIVITY_LABELS)}

INPUT FEATURES PROVIDED:
1. `band_calibrated_cues`: `motion_regime`, `walk_or_rotation`, `posture_regime`, `spectral_regime`.
2. `fine_trajectory_8bin`:
   - `vel_8bin`: 8 bins (~350ms each) of 50ms velocity / noise floor (1.0 = quiet, >1.6 = active).
   - `cross_antenna_ratio_8bin`: 8-bin log(link_00/link_02) relative to bin 0 (exposes step vs U-dip vs oscillation).
   - `active_bins_8`, `peak_bin_index`, `ratio_return_to_start` (0 = returns to start, 1 = permanent shift).
3. `self_calibrated_profile`, `recording_profile`, `spectral_cues`.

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
- If `posture_regime == "neutral"` and `spectral_regime in ("low_freq_bend", "mixed")`:
  Use `fine_trajectory_8bin`: if `ratio_return_to_start >= 0.70` and `vel_8bin` peaks sharply in bins 0-3 and settles,
  consider `sit_down`/`lie_down`; if it bends and returns (`ratio_return_to_start < 0.65` or `net_shift_snr < 2.5`),
  classify as "pick_up".

CONFIDENCE CALIBRATION RULES:
- High (0.80 - 0.99): `band_calibrated_cues` and `fine_trajectory_8bin` agree cleanly.
- Moderate (0.55 - 0.75): Near a boundary or mixed cues with plausible `runner_up`.
- Low (0.35 - 0.50): Conflicting cues across stages.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "activity": "walk",
  "runner_up": "rotation",
  "confidence": 0.80,
  "reason": "Brief explanation citing band_calibrated_cues and fine_trajectory_8bin."
}}
""".strip()


def build_activity_only_prompt_v7(record: dict[str, Any]) -> list[dict[str, str]]:
    feats = record.get("features") or record
    rp = feats.get("recording_profile") or {}
    te = feats.get("temporal_envelope") or {}
    sp = feats.get("subcarrier_profile") or {}
    dp = feats.get("doppler_profile") or {}
    sc = feats.get("self_calibrated_profile") or {}
    ft = feats.get("fine_trajectory_8bin") or {}
    wifi_band = str(record.get("wifi_band", "2.4"))

    spectral_cues = {
        "subcarrier_coherence_ratio": sp.get("subcarrier_coherence_ratio"),
        "mid_freq_ratio_2_6hz": dp.get("mid_freq_ratio_2_6hz"),
        "high_to_low_doppler_ratio": dp.get("high_to_low_doppler_ratio"),
    }
    cues = _compute_band_calibrated_cues(wifi_band, rp, te, sp, dp, sc)

    # V7 stationary refinement: recover Group 1 (act_1_1) and Group 60 (act_60_1) nothing
    delta = float(rp.get("global_rel_motion_delta", 0.0))
    std = float(rp.get("global_rel_trajectory_std", 0.0))
    act_w = float(rp.get("active_window_fraction", 0.0))
    coh = float(sp.get("subcarrier_coherence_ratio", 0.0))
    mid = float(dp.get("mid_freq_ratio_2_6hz", 0.0))
    is_5g = wifi_band.strip().startswith("5")
    if (not is_5g and delta <= 0.020 and std <= 0.023 and act_w <= 0.25 and coh <= 0.38) or (
        is_5g and delta <= 0.015 and std <= 0.022 and act_w <= 0.15 and mid < 0.16
    ):
        cues["motion_regime"] = "stationary"
        cues["walk_or_rotation"] = "n/a"

    payload = {
        "environment": record.get("environment"),
        "wifi_band": wifi_band,
        "band_calibrated_cues": cues,
        "fine_trajectory_8bin": ft,
        "self_calibrated_profile": sc,
        "recording_profile": rp,
        "spectral_cues": spectral_cues,
    }
    user_content = (
        TASK_INSTRUCTION_ACTIVITY_V7
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_ACTIVITY_V7},
        {"role": "user", "content": user_content},
    ]


def prompt_version_activity_v7() -> str:
    return PROMPT_VERSION_ACTIVITY_V7
