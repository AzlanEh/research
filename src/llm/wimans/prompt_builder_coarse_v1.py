"""Coarse 3-group activity prompt builder over V12 Widar2.0 features for WiMANS.

Groups the 9 single-person activities into 3 physically grounded coarse classes:
  - `static_limb`: {nothing, wave} (minimal whole-body CSI displacement)
  - `locomotion`:  {walk, rotation, jump} (sustained/high-AoA dynamic motion)
  - `posture`:     {lie_down, pick_up, sit_down, stand_up} (settled posture transitions)

All quartile boundaries and class signatures are band-stratified (2.4 vs 5 GHz)
and derived strictly from `features_v12_train_cal_45.jsonl` (zero test leakage).
"""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder_activity_v10 import _extract_numeric_map, _to_symbolic
from .prompt_builder_activity_v11 import (
    V10_QUARTILES_BY_BAND,
    WIDAR_QUARTILES_BY_BAND,
    _norm_band_key,
)
from .prompt_builder_activity_v12 import WIDAR2_QUARTILES_BY_BAND

PROMPT_VERSION_COARSE_V1 = "wimans_coarse_activity_v1"
COARSE_ACTIVITY_LABELS = ("static_limb", "locomotion", "posture")

ACTIVITY_TO_COARSE_GROUP: dict[str, str] = {
    "nothing": "static_limb",
    "wave": "static_limb",
    "walk": "locomotion",
    "rotation": "locomotion",
    "jump": "locomotion",
    "lie_down": "posture",
    "pick_up": "posture",
    "sit_down": "posture",
    "stand_up": "posture",
}


def map_activity_to_coarse_group(activity: str) -> str:
    """Map one of the 9 WiMANS fine-grained activities to its coarse group."""
    key = str(activity).strip().lower()
    if key not in ACTIVITY_TO_COARSE_GROUP:
        raise ValueError(f"Unknown WiMANS activity for coarse mapping: {activity!r}")
    return ACTIVITY_TO_COARSE_GROUP[key]


SYSTEM_PROMPT_COARSE_V1 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
for coarse human activity grouping using band-normalized Widar2.0 single-link
features. Every metric is mapped within the recording's Wi-Fi band (2.4 or 5 GHz)
into train-split quartile tokens:
VERY_LOW <= p25, LOW <= p50, HIGH <= p75, VERY_HIGH > p75.

TASK:
Exactly one person is present throughout this recording. Classify the recording
into one of 3 coarse activity groups:
{", ".join(COARSE_ACTIVITY_LABELS)}

GROUP DEFINITIONS & TRAIN-CALIBRATED SIGNATURES (from disjoint train split):
1. `static_limb` (`nothing`, `wave` — stationary or localized limb gesture):
   - Amplitude motion is minimal: `global_rel_trajectory_std` is VERY_LOW or LOW (10/10 on train),
     `active_window_fraction` is VERY_LOW (8/10), `global_rel_motion_delta` is VERY_LOW or LOW (9/10),
     and `subcarrier_coherence_ratio` is VERY_LOW or LOW (8/10).
   - `dfs_spread_hz_mean` is typically HIGH or VERY_HIGH (9/10).

2. `locomotion` (`walk`, `rotation`, `jump` — full-body continuous/dynamic motion):
   - Sustained, multi-angle motion: `active_window_fraction` is HIGH or VERY_HIGH (11/15),
     `global_rel_motion_delta` is HIGH or VERY_HIGH (12/15), and `tail_to_peak_ratio` is
     HIGH or VERY_HIGH (11/15, motion persists late in the recording).
   - Phase & AoA: `phase_vel_rms` is HIGH or VERY_HIGH (11/15), `w2_sage_aoa_std_deg` is
     HIGH or VERY_HIGH (12/15), and `w2_sage_aoa_span_deg` is HIGH or VERY_HIGH (10/15).

3. `posture` (`lie_down`, `pick_up`, `sit_down`, `stand_up` — localized posture transition):
   - Broadband posture shift that settles in place: `global_rel_trajectory_std` is HIGH or
     VERY_HIGH (13/20), `subcarrier_coherence_ratio` is HIGH or VERY_HIGH (13/20), and
     `net_shift_snr` is often HIGH or VERY_HIGH (11/20).
   - Settled tail & narrow AoA (key contrast vs `locomotion`): `tail_to_peak_ratio` is
     LOW or VERY_LOW (14/20), `w2_sage_aoa_std_deg` is LOW or VERY_LOW (15/20), and
     `w2_sage_aoa_span_deg` is LOW or VERY_LOW (15/20).

DECISION STRATEGY:
1. Check `global_rel_trajectory_std`, `active_window_fraction`, `global_rel_motion_delta`,
   and `subcarrier_coherence_ratio`. If nearly all are VERY_LOW/LOW, predict `static_limb`.
2. Otherwise separate `locomotion` vs `posture` using `w2_sage_aoa_std_deg`,
   `w2_sage_aoa_span_deg`, `tail_to_peak_ratio`, and `phase_vel_rms`:
   - HIGH/VERY_HIGH AoA spread + sustained `tail_to_peak_ratio` + HIGH `phase_vel_rms` -> `locomotion`.
   - LOW/VERY_LOW AoA spread + settled `tail_to_peak_ratio` + HIGH `subcarrier_coherence_ratio` -> `posture`.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "coarse_group": "locomotion",
  "runner_up": "posture",
  "confidence": 0.82,
  "reason": "Concise comparison of trajectory_std, active_window_fraction, tail_to_peak_ratio, and SAGE AoA tokens."
}}
""".strip()

TASK_INSTRUCTION_COARSE_V1 = (
    "Exactly one person is present throughout this recording. Classify the band-normalized "
    "CSI + Widar2.0 symbolic profile into one of the 3 coarse groups "
    "(`static_limb`, `locomotion`, `posture`). Report `coarse_group`, `runner_up`, "
    "`confidence`, and `reason`."
)


def build_coarse_activity_prompt_v1(record: dict[str, Any]) -> list[dict[str, str]]:
    """Build a zero-leakage coarse activity grouping prompt from a V12 feature record."""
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
        "vel_shape_8bin": vel_shape_8bin,
    }
    user_content = (
        TASK_INSTRUCTION_COARSE_V1
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_COARSE_V1},
        {"role": "user", "content": user_content},
    ]


def prompt_version_coarse_v1() -> str:
    return PROMPT_VERSION_COARSE_V1
