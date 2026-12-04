#!/usr/bin/env python3
"""Run V12 Widar2.0 Single-Link Band-Stratified evaluation on unseen groups 77 & 92."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.llm.client import LLMClientError, chat_completion, config_summary  # noqa: E402
from llm.wimans.prompt_builder_activity_v12 import (  # noqa: E402
    build_activity_only_prompt_v12,
    prompt_version_activity_v12,
)
from llm.wimans.response_parser_activity import parse_response_activity  # noqa: E402
from run_activity_only_v10 import (  # noqa: E402
    DEFAULT_MAX_ATTEMPTS,
    GROUND_TRUTH_PATH,
    MAX_TOKENS,
    RETRY_BACKOFF_SECONDS,
    TEMPERATURE,
    append_jsonl,
    evaluate_predictions,
    load_json,
    load_jsonl,
    write_json,
)

RESULTS_DIR = ROOT / "results/wimans/activity_only_v12"
UNSEEN_FEATURES_PATH = ROOT / "data/processed/wimans/features_v12_unseen_45.jsonl"
RESULTS_PATH = RESULTS_DIR / "activity_results.jsonl"
EVALUATION_PATH = RESULTS_DIR / "activity_evaluation.json"


def classify_record(record: dict[str, Any], *, max_attempts: int) -> dict[str, Any]:
    messages = build_activity_only_prompt_v12(record)
    last_error: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = chat_completion(messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            parsed = parse_response_activity(response.get("content", ""))
            return {
                **parsed.to_dict(),
                "model": response.get("model"),
                "latency_ms": response.get("latency_ms"),
                "token_usage": response.get("token_usage"),
                "raw_response": response.get("raw_response"),
                "attempts": attempt,
                "prompt_version": prompt_version_activity_v12(),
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
    parser = argparse.ArgumentParser(description="Run V12 Widar2.0 Single-Link evaluation on unseen groups 77 & 92.")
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

    remaining_ids = [sid for sid in sample_ids if sid not in existing_ok]
    print(f"Loaded {len(sample_ids)} UNSEEN test samples (Groups 77 & 92).")
    if args.resume:
        print(f"Resume mode: {len(existing_ok)} already completed [ok], {len(remaining_ids)} remaining.")

    if args.dry_run:
        print(config_summary())
        target_sid = remaining_ids[0] if remaining_ids else sample_ids[0]
        sample_prompt = build_activity_only_prompt_v12(features[target_sid])
        total_chars = sum(len(m["content"]) for m in sample_prompt)
        print(f"Sample {target_sid} prompt built ({total_chars} chars, ~{total_chars // 4} tokens).")
        print("\n--- USER PROMPT PREVIEW ---")
        print(sample_prompt[1]["content"])
        return

    cfg = config_summary()
    if not cfg["api_key_configured"]:
        print("ERROR: LLM_API_KEY is not configured in environment.", file=sys.stderr)
        sys.exit(1)

    if not args.resume and RESULTS_PATH.exists() and RESULTS_PATH.stat().st_size > 0:
        backup_path = RESULTS_DIR / f"activity_results.bak.{int(time.time())}.jsonl"
        RESULTS_PATH.rename(backup_path)
        print(f"Backed up existing results to {backup_path}")

    print(f"Starting inference with model: {cfg['model']} at {cfg['api_base_url']}")
    print(f"Prompt version: {prompt_version_activity_v12()}")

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
            print(f"[{idx}/{len(sample_ids)}] Classifying {sid} (True: {true_act})...", end="", flush=True)
            res = classify_record(features[sid], max_attempts=args.max_attempts)
            entry = {"sample_id": sid, "ground_truth_activity": true_act, **res}
            results_by_id[sid] = entry
            append_jsonl(out_f, entry)
            print(
                f" -> Pred: {res.get('activity')} [{res.get('parse_status')}] "
                f"(Conf: {res.get('confidence')}, Runner-up: {res.get('runner_up', '-')})"
            )

            if res.get("parse_status") != "ok":
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    print("\nStopping early after 3 consecutive errors. Re-run with --resume.", file=sys.stderr)
                    break
            else:
                consecutive_errors = 0

    ordered_results = [results_by_id[sid] for sid in sample_ids if sid in results_by_id]
    eval_report = evaluate_predictions(ordered_results, ground_truth)
    write_json(EVALUATION_PATH, eval_report)
    print("\n" + "=" * 60)
    print("INFERENCE AND EVALUATION COMPLETE (V12 WIDAR2.0 SINGLE-LINK)")
    print(f"Accuracy: {eval_report['accuracy'] * 100:.2f}% ({eval_report['correct_predictions']}/{eval_report['sample_count']})")
    print(f"Macro F1: {eval_report['macro_f1']:.4f}")
    print("Predictions by class:", eval_report["predictions_by_class"])


if __name__ == "__main__":
    main()
