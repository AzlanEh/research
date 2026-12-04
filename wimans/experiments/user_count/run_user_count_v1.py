#!/usr/bin/env python3
"""Run V1 User-Count Estimation (0 vs 1 vs 2+) on unseen WiMANS split."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/activity"))
sys.path.insert(0, str(ROOT / "experiments/coarse_activity"))

from common.llm.client import LLMClientError, chat_completion, config_summary  # noqa: E402
from llm.prompt_builder_user_count_v1 import (  # noqa: E402
    build_user_count_prompt_v1,
    prompt_version_user_count_v1,
)
from llm.response_parser_stages import (  # noqa: E402
    USER_COUNT_LABELS,
    parse_response_user_count,
)
from run_activity_only_v10 import (  # noqa: E402
    DEFAULT_MAX_ATTEMPTS,
    MAX_TOKENS,
    RETRY_BACKOFF_SECONDS,
    TEMPERATURE,
    append_jsonl,
    load_jsonl,
    write_json,
)
from run_coarse_activity_v1 import evaluate_multiclass  # noqa: E402

RESULTS_DIR = ROOT / "results/user_count_v1"
UNSEEN_FEATURES_PATH = ROOT / "data/processed/features_v1_uc_unseen_90.jsonl"
RESULTS_PATH = RESULTS_DIR / "user_count_results.jsonl"
EVALUATION_PATH = RESULTS_DIR / "user_count_evaluation.json"


def classify_record(record: dict[str, Any], *, max_attempts: int) -> dict[str, Any]:
    messages = build_user_count_prompt_v1(record)
    last_error: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = chat_completion(messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            parsed = parse_response_user_count(response.get("content", ""))
            return {
                **parsed.to_dict(label_key="user_count_class"),
                "model": response.get("model"),
                "latency_ms": response.get("latency_ms"),
                "token_usage": response.get("token_usage"),
                "raw_response": response.get("raw_response"),
                "attempts": attempt,
                "prompt_version": prompt_version_user_count_v1(),
            }
        except LLMClientError as exc:
            last_error = str(exc)
            if attempt >= max_attempts:
                return {"parse_status": "client_error", "error": last_error, "attempts": attempt}
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
        except Exception as exc:
            return {"parse_status": "client_error", "error": f"Unexpected: {exc}", "attempts": attempt}
    return {"parse_status": "client_error", "error": last_error or "Unknown error", "attempts": max_attempts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V1 0/1/2+ User-Count evaluation on unseen WiMANS split.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing ok predictions")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts without network calls")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = {row["sample_id"]: row for row in load_jsonl(UNSEEN_FEATURES_PATH)}
    sample_ids = sorted(records.keys())

    existing_ok: dict[str, dict[str, Any]] = {}
    if args.resume and RESULTS_PATH.exists():
        for row in load_jsonl(RESULTS_PATH):
            sid = row.get("sample_id")
            if sid and row.get("parse_status") == "ok":
                existing_ok[sid] = row

    counts = {c: sum(1 for r in records.values() if r["user_count_class"] == c) for c in USER_COUNT_LABELS}
    print(f"Loaded {len(sample_ids)} UNSEEN V1 user-count samples: {counts}.")
    if args.dry_run:
        print(config_summary())
        sample_prompt = build_user_count_prompt_v1(records[sample_ids[0]])
        total_chars = sum(len(m["content"]) for m in sample_prompt)
        print(
            f"Sample {sample_ids[0]} (True: {records[sample_ids[0]]['user_count_class']}, "
            f"n={records[sample_ids[0]]['number_of_users']}) prompt built ({total_chars} chars, ~{total_chars // 4} tokens)."
        )
        print("\n--- USER PROMPT PREVIEW ---")
        print(sample_prompt[1]["content"])
        return

    cfg = config_summary()
    if not cfg["api_key_configured"]:
        print("ERROR: LLM_API_KEY is not configured in environment.", file=sys.stderr)
        sys.exit(1)

    if not args.resume and RESULTS_PATH.exists() and RESULTS_PATH.stat().st_size > 0:
        backup_path = RESULTS_DIR / f"user_count_results.bak.{int(time.time())}.jsonl"
        RESULTS_PATH.rename(backup_path)
        print(f"Backed up existing results to {backup_path}")

    print(f"Starting inference with model: {cfg['model']} at {cfg['api_base_url']}")
    print(f"Prompt version: {prompt_version_user_count_v1()}")

    results_by_id: dict[str, dict[str, Any]] = dict(existing_ok)
    with RESULTS_PATH.open("w", encoding="utf-8") as out_f:
        for sid in sample_ids:
            if sid in existing_ok:
                append_jsonl(out_f, existing_ok[sid])

        consecutive_errors = 0
        for idx, sid in enumerate(sample_ids, 1):
            if sid in existing_ok:
                continue
            true_cls = records[sid]["user_count_class"]
            print(f"[{idx}/{len(sample_ids)}] Classifying {sid} (True: {true_cls})...", end="", flush=True)
            res = classify_record(records[sid], max_attempts=args.max_attempts)
            entry = {
                "sample_id": sid,
                "ground_truth_user_count_class": true_cls,
                "ground_truth_number_of_users": records[sid].get("number_of_users"),
                **res,
            }
            results_by_id[sid] = entry
            append_jsonl(out_f, entry)
            print(f" -> Pred: {res.get('user_count_class')} [{res.get('parse_status')}] (Conf: {res.get('confidence')})")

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
        labels=USER_COUNT_LABELS,
        gt_key="ground_truth_user_count_class",
        pred_key="user_count_class",
    )
    write_json(EVALUATION_PATH, eval_report)
    print("\n" + "=" * 60)
    print("INFERENCE AND EVALUATION COMPLETE (V1 USER-COUNT 0 vs 1 vs 2+)")
    print(f"Accuracy: {eval_report['accuracy'] * 100:.2f}% ({eval_report['correct_predictions']}/{eval_report['sample_count']})")
    print(f"Macro F1: {eval_report['macro_f1']:.4f}")
    print(f"Predictions by class: {eval_report['predictions_by_class']}")


if __name__ == "__main__":
    main()
