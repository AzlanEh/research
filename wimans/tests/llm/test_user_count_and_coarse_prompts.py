"""Unit tests for V1 user-count (0/1/2+) and V1 coarse activity grouping stages."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/activity"))
sys.path.insert(0, str(ROOT / "experiments/coarse_activity"))

from llm.prompt_builder_coarse_v1 import (
    COARSE_ACTIVITY_LABELS,
    build_coarse_activity_prompt_v1,
    map_activity_to_coarse_group,
)
from llm.prompt_builder_user_count_v1 import build_user_count_prompt_v1
from llm.response_parser_stages import (
    parse_response_coarse_activity,
    parse_response_user_count,
)
from preprocessing.extract_features_v1_user_count import (
    _effective_rank,
    user_count_label,
)
from run_coarse_activity_v1 import evaluate_multiclass


def test_user_count_label_and_effective_rank():
    assert user_count_label(0) == "0"
    assert user_count_label(1) == "1"
    assert user_count_label(2) == "2+"
    assert user_count_label(5) == "2+"

    t = np.linspace(0, 1, 50)[:, None]
    rank1 = np.sin(2 * np.pi * t) @ np.ones((1, 8))
    rng = np.random.default_rng(0)
    full_rank = rng.normal(size=(50, 8))
    assert _effective_rank(rank1) < 1.5
    assert _effective_rank(full_rank) > 5.0


def test_user_count_prompt_excludes_ground_truth():
    record = {
        "sample_id": "act_999_1",
        "group_id": 999,
        "environment": "meeting_room",
        "wifi_band": "2.4",
        "number_of_users": 3,
        "user_count_class": "2+",
        "activities": ["walk", "wave", "sit_down"],
        "features": {
            "phase_vel_rms": 0.72,
            "phase_vel_90": 0.98,
            "pv_active_frac": 0.94,
            "pv_iqr": 0.27,
            "amp_eff_rank": 10.9,
            "phase_eff_rank": 13.8,
            "link_mean_abs_corr": 0.61,
        },
    }
    messages = build_user_count_prompt_v1(record)
    assert len(messages) == 2
    user_msg = messages[1]["content"]
    assert "act_999_1" not in user_msg
    assert "number_of_users" not in user_msg
    assert '"user_count_class"' not in user_msg
    assert "activities" not in user_msg
    assert '"amp_eff_rank":"VERY_HIGH"' in user_msg
    assert '"link_mean_abs_corr":"VERY_HIGH"' in user_msg


def test_coarse_mapping_and_prompt_excludes_ground_truth():
    assert map_activity_to_coarse_group("nothing") == "static_limb"
    assert map_activity_to_coarse_group("wave") == "static_limb"
    assert map_activity_to_coarse_group("walk") == "locomotion"
    assert map_activity_to_coarse_group("rotation") == "locomotion"
    assert map_activity_to_coarse_group("jump") == "locomotion"
    assert map_activity_to_coarse_group("lie_down") == "posture"
    assert map_activity_to_coarse_group("pick_up") == "posture"
    assert map_activity_to_coarse_group("sit_down") == "posture"
    assert map_activity_to_coarse_group("stand_up") == "posture"
    with pytest.raises(ValueError):
        map_activity_to_coarse_group("unknown_act")

    record = {
        "sample_id": "act_77_1",
        "group_id": 77,
        "environment": "empty_room",
        "wifi_band": "2.4",
        "activity": "wave",
        "features": {
            "recording_profile": {"global_rel_motion_delta": 0.01, "active_window_fraction": 0.05},
            "widar_physics": {"dfs_spread_hz_mean": 12.0},
            "widar2_trajectory": {"w2_sage_aoa_std_deg": 8.0},
            "fine_trajectory_8bin": {"vel_8bin": [1.0, 1.1, 1.5, 1.9, 1.0, 1.0, 1.0, 1.0]},
        },
    }
    messages = build_coarse_activity_prompt_v1(record)
    user_msg = messages[1]["content"]
    assert "act_77_1" not in user_msg
    assert '"activity"' not in user_msg
    assert '"QUIET"' in user_msg and '"ACTIVE"' in user_msg


def test_parsers_user_count_and_coarse():
    ok_uc = parse_response_user_count(
        '```json\n{"user_count_class":"2+","runner_up":"1","confidence":0.87,"reason":"High rank and corr."}\n```'
    )
    assert ok_uc.status == "ok"
    assert ok_uc.label == "2+"
    assert ok_uc.runner_up == "1"
    assert ok_uc.confidence == pytest.approx(0.87)

    bad_uc = parse_response_user_count('{"user_count_class":"5","confidence":0.8,"reason":"x"}')
    assert bad_uc.status == "schema_error"

    ok_cg = parse_response_coarse_activity(
        json.dumps(
            {
                "coarse_group": "posture",
                "runner_up": "locomotion",
                "confidence": 0.78,
                "reason": "Low tail_to_peak_ratio and narrow AoA.",
            }
        )
    )
    assert ok_cg.status == "ok"
    assert ok_cg.label == "posture"

    bad_conf = parse_response_coarse_activity(
        '{"coarse_group":"posture","confidence":true,"reason":"Invalid bool."}'
    )
    assert bad_conf.status == "value_error"

    empty = parse_response_coarse_activity("   ")
    assert empty.status == "empty"


def test_evaluate_multiclass_metrics():
    rows = [
        {"ground_truth_group": "static_limb", "coarse_group": "static_limb", "parse_status": "ok"},
        {"ground_truth_group": "locomotion", "coarse_group": "locomotion", "parse_status": "ok"},
        {"ground_truth_group": "posture", "coarse_group": "locomotion", "parse_status": "ok"},
        {"ground_truth_group": "posture", "coarse_group": None, "parse_status": "json_error"},
    ]
    rep = evaluate_multiclass(
        rows,
        labels=COARSE_ACTIVITY_LABELS,
        gt_key="ground_truth_group",
        pred_key="coarse_group",
    )
    assert rep["sample_count"] == 4
    assert rep["correct_predictions"] == 2
    assert rep["parse_errors"] == 1
    assert rep["accuracy"] == pytest.approx(0.5)
    assert rep["confusion_matrix"]["posture"]["locomotion"] == 1
