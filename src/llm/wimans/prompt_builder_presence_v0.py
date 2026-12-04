"""V0 Binary Person Presence (present vs absent) LLM prompt builder for WiMANS.

Uses train-only quartiles and midpoint threshold (0.3856) computed strictly
from `features_v0_train_60.jsonl` (zero test leakage) over CFO-cancelled
CSI-ratio phase velocity (`phase_vel_rms`, F=379.03 on train).
"""

from __future__ import annotations

import json
from typing import Any

from .prompt_builder_activity_v10 import _to_symbolic

PROMPT_VERSION_PRESENCE_V0 = "wimans_presence_binary_v0_clean"
PRESENCE_LABELS = ("absent", "present")

# Quartiles (p25, p50, p75) computed strictly from features_v0_train_60.jsonl
V0_TRAIN_QUARTILES: dict[str, tuple[float, float, float]] = {
    "phase_vel_rms": (0.17116, 0.29924, 0.59962),
    "amp_traj_std": (0.07004, 0.07459, 0.07924),
}
TRAIN_PHASE_VEL_MIDPOINT = 0.3856  # midpoint of train absent median (0.1711) and present median (0.6002)

SYSTEM_PROMPT_PRESENCE_V0 = f"""
You are an expert RF sensing system analyzing Wi-Fi Channel State Information (CSI)
to detect whether at least one person is present in the room (`present`) or the
room is completely empty (`absent`).

Each metric is mapped to a train-split quartile token:
VERY_LOW <= p25, LOW <= p50, HIGH <= p75, VERY_HIGH > p75.

TRAIN-CALIBRATED PRESENCE SIGNATURES (computed from group-disjoint train split):
1. `absent` (Empty room — static multipath + receiver noise only):
   - `phase_vel_rms` is VERY_LOW or LOW, and `phase_vel_rms_raw < {TRAIN_PHASE_VEL_MIDPOINT}` (train median = 0.1711).
   - Note: `amp_traj_std` can vary with room layout and MUST NOT override a low `phase_vel_rms_raw`.

2. `present` (1+ person in room — stationary breathing/sway or active movement):
   - `phase_vel_rms` is HIGH or VERY_HIGH, or `phase_vel_rms_raw >= {TRAIN_PHASE_VEL_MIDPOINT}` (train median = 0.6002).

DECISION RULE:
- If `phase_vel_rms_raw >= {TRAIN_PHASE_VEL_MIDPOINT}` (or `phase_vel_rms` in {{HIGH, VERY_HIGH}}): predict `present`.
- If `phase_vel_rms_raw < {TRAIN_PHASE_VEL_MIDPOINT}` (and `phase_vel_rms` in {{VERY_LOW, LOW}}): predict `absent`.

CONFIDENCE CALIBRATION:
- Far from {TRAIN_PHASE_VEL_MIDPOINT} (e.g. < 0.28 or > 0.48): 0.85 - 0.99.
- Near {TRAIN_PHASE_VEL_MIDPOINT} (0.28 - 0.48): 0.55 - 0.80.

OUTPUT FORMAT (exact JSON only, no Markdown fences):
{{
  "presence": "present",
  "confidence": 0.90,
  "reason": "Concise explanation citing phase_vel_rms_raw relative to {TRAIN_PHASE_VEL_MIDPOINT}."
}}
""".strip()

TASK_INSTRUCTION_PRESENCE_V0 = (
    "Determine whether a person is `present` or `absent` in this Wi-Fi CSI recording. "
    "Return JSON with `presence` ('absent' or 'present'), `confidence`, and `reason`."
)


def build_presence_prompt_v0(record: dict[str, Any]) -> list[dict[str, str]]:
    feats = record.get("features") or record
    symbolic = {
        k: _to_symbolic(float(feats[k]), *V0_TRAIN_QUARTILES[k])
        for k in V0_TRAIN_QUARTILES
        if k in feats and isinstance(feats[k], (int, float))
    }
    payload = {
        "environment": record.get("environment"),
        "wifi_band": str(record.get("wifi_band", "2.4")),
        "symbolic_profile": symbolic,
        "phase_vel_rms_raw": feats.get("phase_vel_rms"),
    }
    user_content = (
        TASK_INSTRUCTION_PRESENCE_V0
        + "\n\nCSI-derived input:\n"
        + json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n\nReturn the required JSON object only."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_PRESENCE_V0},
        {"role": "user", "content": user_content},
    ]


def prompt_version_presence_v0() -> str:
    return PROMPT_VERSION_PRESENCE_V0
