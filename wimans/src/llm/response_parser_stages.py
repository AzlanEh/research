"""Strict JSON parsers for V1 user-count (0/1/2+) and coarse activity grouping."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .prompt_builder_coarse_v1 import COARSE_ACTIVITY_LABELS
from .response_parser import _extract_json_object

USER_COUNT_LABELS = ("0", "1", "2+")


@dataclass(frozen=True)
class LabelParseResult:
    """Validated prediction parsed from an LLM JSON response."""

    status: str
    label: str | None = None
    runner_up: str | None = None
    confidence: float | None = None
    reason: str | None = None
    raw_content: str = ""
    error_message: str | None = None

    def to_dict(self, *, label_key: str) -> dict[str, Any]:
        return {
            "parse_status": self.status,
            label_key: self.label,
            "runner_up": self.runner_up,
            "confidence": self.confidence,
            "reason": self.reason,
            "raw_content": self.raw_content,
            "error_message": self.error_message,
        }


def parse_labeled_json_response(
    content: str,
    *,
    label_key: str,
    allowed_labels: tuple[str, ...],
) -> LabelParseResult:
    """Parse and validate a single-label classification JSON response."""
    if not content or not content.strip():
        return LabelParseResult(
            "empty",
            raw_content=content or "",
            error_message="LLM response was empty.",
        )

    json_text = _extract_json_object(content)
    if json_text is None:
        return LabelParseResult(
            "json_error",
            raw_content=content,
            error_message="No JSON object found in LLM response.",
        )

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        return LabelParseResult(
            "json_error",
            raw_content=content,
            error_message=f"JSON parse error: {exc}",
        )

    if not isinstance(data, dict):
        return LabelParseResult(
            "schema_error",
            raw_content=content,
            error_message="Top-level JSON value must be an object.",
        )

    missing = {label_key, "confidence", "reason"} - set(data.keys())
    if missing:
        return LabelParseResult(
            "schema_error",
            raw_content=content,
            error_message=f"Missing required keys: {sorted(missing)}",
        )

    raw_label = data.get(label_key)
    label = str(raw_label).strip() if raw_label is not None and not isinstance(raw_label, bool) else ""
    if label not in allowed_labels:
        return LabelParseResult(
            "schema_error",
            raw_content=content,
            error_message=f"Invalid {label_key}: {raw_label!r}",
        )

    runner_up_raw = data.get("runner_up")
    runner_up: str | None = None
    if runner_up_raw is not None:
        cand = str(runner_up_raw).strip()
        if cand in allowed_labels:
            runner_up = cand

    confidence = data.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not (0.0 <= float(confidence) <= 1.0)
    ):
        return LabelParseResult(
            "value_error",
            label=label,
            runner_up=runner_up,
            raw_content=content,
            error_message=f"Invalid confidence: {confidence!r}",
        )

    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return LabelParseResult(
            "schema_error",
            label=label,
            runner_up=runner_up,
            confidence=float(confidence),
            raw_content=content,
            error_message="Reason must be a non-empty string.",
        )

    return LabelParseResult(
        "ok",
        label=label,
        runner_up=runner_up,
        confidence=float(confidence),
        reason=reason.strip(),
        raw_content=content,
    )


def parse_response_user_count(content: str) -> LabelParseResult:
    """Parse a V1 user-count ('0', '1', '2+') JSON response."""
    return parse_labeled_json_response(
        content,
        label_key="user_count_class",
        allowed_labels=USER_COUNT_LABELS,
    )


def parse_response_coarse_activity(content: str) -> LabelParseResult:
    """Parse a coarse activity group ('static_limb', 'locomotion', 'posture') JSON response."""
    return parse_labeled_json_response(
        content,
        label_key="coarse_group",
        allowed_labels=COARSE_ACTIVITY_LABELS,
    )
