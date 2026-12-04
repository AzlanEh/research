#!/usr/bin/env python3
"""Run V1 Coarse Activity Grouping (static_limb / locomotion / posture) on unseen WiMANS V12 split."""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.llm.client import LLMClientError, chat_completion, config_summary  # noqa: E402
from llm.wimans.prompt_builder_coarse_v1 import (  # noqa: E402
    COARSE_ACTIVITY_LABELS,
    build_coarse_activity_prompt_v1,
    map_activity_to_coarse_group,
    prompt_version_coarse_v1,
)
from llm.wimans.response_parser_stages import parse_response_coarse_activity  # noqa: E402
from run_activity_only_v10 import (  # noqa: E402
    DEFAULT_MAX_ATTEMPTS,
    GROUND_TRUTH_PATH,
    MAX_TOKENS,
    RETRY_BACKOFF_SECONDS,
    TEMPERATURE,
    append_jsonl,
    load_json,
    load_jsonl,
    write_json,
)

RESULTS_DIR = ROOT / "results/wimans/coarse_activity_v1"
UNSEEN_FEATURES_PATH = ROOT / "data/processed/wimans/features_v12_unseen_45.jsonl"
RESULTS_PATH = RESULTS_DIR / "coarse_results.jsonl"
EVALUATION_PATH = RESULTS_DIR / "coarse_evaluation.json"


def classify_record(record: dict[str, Any], *, max_attempts: int) -> dict[str, Any]:
    messages = build_coarse_activity_prompt_v1(record)
    last_error: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = chat_completion(messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            parsed = parse_response_coarse_activity(response.get("content", ""))
            return {
                **parsed.to_dict(label_key="coarse_group"),
                "model": response.get("model"),
                "latency_ms": response.get("latency_ms"),
                "token_usage": response.get("token_usage"),
                "raw_response": response.get("raw_response"),
                "attempts": attempt,
                "prompt_version": prompt_version_coarse_v1(),
            }
        except LLMClientError as exc:
            last_error = str(exc)
            if attempt >= max_attempts:
                return {"parse_status": "client_error", "error": last_error, "attempts": attempt}
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
        except Exception as exc:
            return {"parse_status": "client_error", "error": f"Unexpected: {exc}", "attempts": attempt}
    return {"parse_status": "client_error", "error": last_error or "Unknown error", "attempts": max_attempts}


def evaluate_multiclass(
    results: list[dict[str, Any]],
    *,
    labels: tuple[str, ...],
    gt_key: str,
    pred_key: str,
) -> dict[str, Any]:
    """Compute accuracy, macro F1, per-class metrics, and confusion matrix."""
    total = len(results)
    if total == 0:
        return {"error": "No results to evaluate"}

    correct = 0
    errors = 0
    support: dict[str, int] = defaultdict(int)
    predicted: dict[str, int] = defaultdict(int)
    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    confusion: dict[str, dict[str, int]] = {g: {p: 0 for p in labels} for g in labels}

    for item in results:
        gt = item[gt_key]
        support[gt] += 1
        pred = item.get(pred_key)
        if item.get("parse_status") == "ok" and pred in labels:
            predicted[pred] += 1
            confusion[gt][pred] += 1
            if pred == gt:
                correct += 1
                tp[gt] += 1
            else:
                fp[pred] += 1
                fn[gt] += 1
        else:
            errors += 1
            fn[gt] += 1

    f1s = []
    per_class = {}
    for lbl in labels:
        prec = tp[lbl] / (tp[lbl] + fp[lbl]) if (tp[lbl] + fp[lbl]) > 0 else 0.0
        rec = tp[lbl] / (tp[lbl] + fn[lbl]) if (tp[lbl] + fn[lbl]) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[lbl] = {
            "support": support[lbl],
            "predicted": predicted[lbl],
            "true_positive": tp[lbl],
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    return {
        "sample_count": total,
        "correct_predictions": correct,
        "accuracy": round(correct / total, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "parse_errors": errors,
        "predictions_by_class": {lbl: predicted[lbl] for lbl in labels},
        "per_class_metrics": per_class,
        "confusion_matrix": confusion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V1 Coarse Activity Grouping on unseen WiMANS V12 split.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing ok predictions")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts without network calls")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ground_truth = load_json(GROUND_TRUTH_PATH)
    features = {row["sample_id"]: row for row in load_jsonl(UNSEEN_FEATURES_PATH)}
    sample_ids = sorted(features.keys())

    existing_ok: dict[str, dict[str, Any]] = {}
    if args.resume and RESULTS_PATH.exists():
        for row in load_jsonl(RESULTS_PATH):
            sid = row.get("sample_id")
            if sid and row.get("parse_status") == "ok":
                existing_ok[sid] = row

    print(f"Loaded {len(sample_ids)} UNSEEN V12 samples for 3-group coarse classification.")
    if args.dry_run:
        print(config_summary())
        sample_prompt = build_coarse_activity_prompt_v1(features[sample_ids[0]])
        total_chars = sum(len(m["content"]) for m in sample_prompt)
        gt_act = ground_truth[sample_ids[0]]["activity"]
        gt_grp = map_activity_to_coarse_group(gt_act)
        print(f"Sample {sample_ids[0]} (True: {gt_act} -> {gt_grp}) prompt built ({total_chars} chars, ~{total_chars // 4} tokens).")
        print("\n--- USER PROMPT PREVIEW ---")
        print(sample_prompt[1]["content"])
        return

    cfg = config_summary()
    if not cfg["api_key_configured"]:
        print("ERROR: LLM_API_KEY is not configured in environment.", file=sys.stderr)
        sys.exit(1)

    if not args.resume and RESULTS_PATH.exists() and RESULTS_PATH.stat().st_size > 0:
        backup_path = RESULTS_DIR / f"coarse_results.bak.{int(time.time())}.jsonl"
        RESULTS_PATH.rename(backup_path)
        print(f"Backed up existing results to {backup_path}")

    print(f"Starting inference with model: {cfg['model']} at {cfg['api_base_url']}")
    print(f"Prompt version: {prompt_version_coarse_v1()}")

    results_by_id: dict[str, dict[str, Any]] = dict(existing_ok)
    with RESULTS_PATH.open("w", encoding="utf-8") as out_f:
        for sid in sample_ids:
            if sid in existing_ok:
                append_jsonl(out_f, existing_ok[sid])

        consecutive_errors = 0
        for idx, sid in enumerate(sample_ids, 1):
            if sid in existing_ok:
                continue
            true_act = ground_truth[sid]["activity"]
            true_grp = map_activity_to_coarse_group(true_act)
            print(f"[{idx}/{len(sample_ids)}] Classifying {sid} (True: {true_act} -> {true_grp})...", end="", flush=True)
            res = classify_record(features[sid], max_attempts=args.max_attempts)
            entry = {
                "sample_id": sid,
                "ground_truth_activity": true_act,
                "ground_truth_group": true_grp,
                **res,
            }
            results_by_id[sid] = entry
            append_jsonl(out_f, entry)
            print(f" -> Pred: {res.get('coarse_group')} [{res.get('parse_status')}] (Conf: {res.get('confidence')})")

            if res.get("parse_status") != "ok":
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    print("\nStopping early after 3 consecutive errors. Re-run with --resume.", file=sys.stderr)
                    break
            else:
                consecutive_errors = 0

    ordered_results = [results_by_id[sid] for sid in sample_ids if sid in results_by_id]
    eval_report = evaluate_multiclass(
        ordered_results,
        labels=COARSE_ACTIVITY_LABELS,
        gt_key="ground_truth_group",
        pred_key="coarse_group",
    )
    write_json(EVALUATION_PATH, eval_report)
    print("\n" + "=" * 60)
    print("INFERENCE AND EVALUATION COMPLETE (V1 COARSE ACTIVITY GROUPING)")
    print(f"Accuracy: {eval_report['accuracy'] * 100:.2f}% ({eval_report['correct_predictions']}/{eval_report['sample_count']})")
    print(f"Macro F1: {eval_report['macro_f1']:.4f}")
    print(f"Predictions by class: {eval_report['predictions_by_class']}")


if __name__ == "__main__":
    main()
