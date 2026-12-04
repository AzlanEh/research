"""V1 User-Count Estimation (0 vs 1 vs 2+) LLM prompt builder for WiMANS.

Uses train-only quartiles and class medians computed strictly from
`features_v1_uc_train_90.jsonl` (zero test leakage) over CFO-cancelled CSI-ratio
phase velocity, dynamic SVD effective ranks (`amp_eff_rank`, `phase_eff_rank`),
and cross-link envelope correlation (`link_mean_abs_corr`).
"""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder_activity_v10 import _to_symbolic
from .response_parser_stages import USER_COUNT_LABELS

PROMPT_VERSION_USER_COUNT_V1 = "wimans_user_count_v1"

# Quartiles (p25, p50, p75) computed strictly from features_v1_uc_train_90.jsonl
V1_UC_TRAIN_QUARTILES: dict[str, tuple[float, float, float]] = {
    "phase_vel_rms": (0.17727, 0.54113, 0.68353),
    "phase_vel_90": (0.23433, 0.72697, 0.92527),
    "pv_active_frac": (0.00000, 0.73385, 0.92292),
    "pv_iqr": (0.07366, 0.20371, 0.27846),
    "amp_eff_rank": (5.72312, 7.29145, 9.65757),
    "phase_eff_rank": (7.97520, 10.30160, 13.38472),
    "link_mean_abs_corr": (0.33200, 0.44350, 0.56030),
}

TRAIN_PRESENCE_PV_CUTOFF = 0.35  # Separates 0 (train med 0.171) from 1+ (train med >= 0.600)

SYSTEM_PROMPT_USER_COUNT_V1 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
to estimate room occupancy in three classes:
- `0`: empty room (no people present)
- `1`: single person present (stationary or active)
- `2+`: multiple people present (2 to 5 people simultaneously)

Each physical metric has been mapped to a train-split quartile token:
VERY_LOW <= p25, LOW <= p50, HIGH <= p75, VERY_HIGH > p75.

TRAIN-CALIBRATED OCCUPANCY SIGNATURES (computed strictly from disjoint train split):
1. `0` (Empty room — static multipath + receiver noise only):
   - `phase_vel_rms` is VERY_LOW (train median = 0.171, typically < {TRAIN_PRESENCE_PV_CUTOFF})
     and `pv_active_frac` is VERY_LOW (train median = 0.000).
   - `amp_eff_rank` is VERY_LOW (train median = 5.55), `link_mean_abs_corr` is VERY_LOW (0.345).

2. `1` (Single person — one dominant dynamic scatterer):
   - Presence confirmed: `phase_vel_rms` is HIGH/VERY_HIGH (train median = 0.600) or
     `pv_active_frac` is HIGH (train median = 0.847) — clearly above empty-room noise.
   - Single-mode spatial rank & cross-link coupling: `amp_eff_rank` is typically LOW or HIGH
     (train median = 8.27 vs 10.27 for `2+`), `phase_eff_rank` is LOW (train median = 9.45 vs
     13.74 for `2+`), and `link_mean_abs_corr` is LOW or HIGH (train median = 0.429 vs 0.588 for `2+`).

3. `2+` (Multiple people — multiple simultaneous dynamic scatterers):
   - Presence confirmed: `phase_vel_rms` is HIGH/VERY_HIGH (train median = 0.689) and
     `pv_active_frac` is HIGH/VERY_HIGH (train median = 0.918).
   - Multi-mode spatial rank & broad cross-link modulation (key contrast vs `1`):
     `link_mean_abs_corr` is VERY_HIGH (or > 0.50; train median = 0.588),
     `amp_eff_rank` is VERY_HIGH (or > 9.3; train median = 10.27), and
     `phase_eff_rank` is HIGH/VERY_HIGH (train median = 13.74).

DECISION STRATEGY:
1. First separate `0` vs `1+`: if `pv_active_frac` is VERY_LOW (or `phase_vel_rms_raw < {TRAIN_PRESENCE_PV_CUTOFF}`
   and `pv_active_frac_raw < 0.20`), predict `0`.
2. Next separate `1` vs `2+` using the multi-user spatial rank and link-correlation evidence
   (`link_mean_abs_corr`, `amp_eff_rank`, `phase_eff_rank`, and `phase_vel_rms`):
   - When at least two of (`link_mean_abs_corr`, `amp_eff_rank`, `phase_eff_rank`) are VERY_HIGH
     (or clearly above the `1` vs `2+` train midpoints: corr > 0.51, amp_eff_rank > 9.27, phase_eff_rank > 11.6),
     predict `2+`.
   - When they sit in the LOW / moderate HIGH range (`corr < 0.50`, `amp_eff_rank < 9.27`), predict `1`.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "user_count_class": "1",
  "runner_up": "2+",
  "confidence": 0.85,
  "reason": "Concise comparison of phase_vel_rms, pv_active_frac, amp_eff_rank, phase_eff_rank, and link_mean_abs_corr."
}}
""".strip()

TASK_INSTRUCTION_USER_COUNT_V1 = (
    "Estimate the room occupancy class (`0`, `1`, or `2+`) from the Wi-Fi CSI symbolic "
    "and raw physical metrics below. Return JSON with `user_count_class`, `runner_up`, "
    "`confidence`, and `reason`."
)


def build_user_count_prompt_v1(record: dict[str, Any]) -> list[dict[str, str]]:
    """Build a zero-leakage V1 user-count prompt from a V1 feature record."""
    feats = record.get("features") or record
    symbolic = {
        k: _to_symbolic(float(feats[k]), *V1_UC_TRAIN_QUARTILES[k])
        for k in V1_UC_TRAIN_QUARTILES
        if k in feats and isinstance(feats[k], (int, float))
    }
    payload = {
        "environment": record.get("environment"),
        "wifi_band": str(record.get("wifi_band", "2.4")),
        "symbolic_profile": symbolic,
        "key_metrics_raw": {
            k: feats.get(k)
            for k in (
                "phase_vel_rms",
                "pv_active_frac",
                "amp_eff_rank",
                "phase_eff_rank",
                "link_mean_abs_corr",
            )
            if k in feats
        },
    }
    user_content = (
        TASK_INSTRUCTION_USER_COUNT_V1
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_USER_COUNT_V1},
        {"role": "user", "content": user_content},
    ]


def prompt_version_user_count_v1() -> str:
    return PROMPT_VERSION_USER_COUNT_V1
