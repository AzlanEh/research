#!/usr/bin/env python3
"""Run V0 Binary Presence Detection (present vs absent) on unseen WiMANS split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.llm.client import LLMClientError, chat_completion, config_summary  # noqa: E402
from llm.wimans.prompt_builder_presence_v0 import (  # noqa: E402
    build_presence_prompt_v0,
    prompt_version_presence_v0,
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

RESULTS_DIR = ROOT / "results/wimans/presence_v0"
UNSEEN_FEATURES_PATH = ROOT / "data/processed/wimans/features_v0_unseen_60.jsonl"
RESULTS_PATH = RESULTS_DIR / "presence_results.jsonl"
EVALUATION_PATH = RESULTS_DIR / "presence_evaluation.json"


def _parse_presence_response(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"parse_status": "json_error", "error": str(exc), "raw_text": raw_text}

    pres = str(obj.get("presence", "")).strip().lower()
    if pres not in {"absent", "present"}:
        return {"parse_status": "invalid_label", "error": f"Invalid presence: {pres!r}", "raw_text": raw_text}

    conf = obj.get("confidence", 0.5)
    try:
        conf_f = max(0.0, min(1.0, float(conf)))
    except (TypeError, ValueError):
        conf_f = 0.5

    return {
        "parse_status": "ok",
        "presence": pres,
        "confidence": conf_f,
        "reason": str(obj.get("reason", "")),
    }


def classify_record(record: dict[str, Any], *, max_attempts: int) -> dict[str, Any]:
    messages = build_presence_prompt_v0(record)
    last_error: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = chat_completion(messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            parsed = _parse_presence_response(response.get("content", ""))
            return {
                **parsed,
                "model": response.get("model"),
                "latency_ms": response.get("latency_ms"),
                "token_usage": response.get("token_usage"),
                "attempts": attempt,
                "prompt_version": prompt_version_presence_v0(),
            }
        except LLMClientError as exc:
            last_error = str(exc)
            if attempt >= max_attempts:
                return {"parse_status": "client_error", "error": last_error, "attempts": attempt}
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
        except Exception as exc:
            return {"parse_status": "client_error", "error": f"Unexpected: {exc}", "attempts": attempt}
    return {"parse_status": "client_error", "error": last_error or "Unknown error", "attempts": max_attempts}


def evaluate_presence(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    tp = tn = fp = fn = errors = 0
    for r in results:
        gt = r["ground_truth_presence"]
        if r.get("parse_status") != "ok":
            errors += 1
            continue
        pred = r["presence"]
        if pred == "present" and gt == "present":
            tp += 1
        elif pred == "absent" and gt == "absent":
            tn += 1
        elif pred == "present" and gt == "absent":
            fp += 1
        else:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "sample_count": total,
        "correct_predictions": tp + tn,
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "precision_present": round(prec, 4),
        "recall_present": round(rec, 4),
        "f1_present": round(f1, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "parse_errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V0 Binary Presence evaluation on unseen WiMANS split.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing ok predictions")
    parser.add_argument("--dry-run", action="store_true", help="Build prompts without network calls")
    parser.add_argument("--full-unseen", action="store_true", help="Evaluate all 99 absent + 99 present (198 samples)")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    args = parser.parse_args()

    results_dir = ROOT / "results/wimans/presence_v0_198" if args.full_unseen else RESULTS_DIR
    features_path = ROOT / "data/processed/wimans/features_v0_unseen_198.jsonl" if args.full_unseen else UNSEEN_FEATURES_PATH
    results_path = results_dir / "presence_results.jsonl"
    evaluation_path = results_dir / "presence_evaluation.json"

    results_dir.mkdir(parents=True, exist_ok=True)
    records = {row["sample_id"]: row for row in load_jsonl(features_path)}
    sample_ids = sorted(records.keys())

    existing_ok: dict[str, dict[str, Any]] = {}
    if args.resume and results_path.exists():
        for row in load_jsonl(results_path):
            sid = row.get("sample_id")
            if sid and row.get("parse_status") == "ok":
                existing_ok[sid] = row

    n_abs = sum(1 for r in records.values() if r["presence"] == "absent")
    n_pres = sum(1 for r in records.values() if r["presence"] == "present")
    print(f"Loaded {len(sample_ids)} UNSEEN V0 presence samples ({n_abs} absent, {n_pres} present).")
    if args.dry_run:
        print(config_summary())
        sample_prompt = build_presence_prompt_v0(records[sample_ids[0]])
        total_chars = sum(len(m["content"]) for m in sample_prompt)
        print(f"Sample {sample_ids[0]} (True: {records[sample_ids[0]]['presence']}) prompt built ({total_chars} chars).")
        print("\n--- USER PROMPT PREVIEW ---")
        print(sample_prompt[1]["content"])
        return

    cfg = config_summary()
    if not cfg["api_key_configured"]:
        print("ERROR: LLM_API_KEY is not configured in environment.", file=sys.stderr)
        sys.exit(1)

    if not args.resume and results_path.exists() and results_path.stat().st_size > 0:
        backup_path = results_dir / f"presence_results.bak.{int(time.time())}.jsonl"
        results_path.rename(backup_path)
        print(f"Backed up existing results to {backup_path}")

    print(f"Starting inference with model: {cfg['model']} at {cfg['api_base_url']}")
    print(f"Prompt version: {prompt_version_presence_v0()}")

    results_by_id: dict[str, dict[str, Any]] = dict(existing_ok)
    with results_path.open("w", encoding="utf-8") as out_f:
        for sid in sample_ids:
            if sid in existing_ok:
                append_jsonl(out_f, existing_ok[sid])

        consecutive_errors = 0
        for idx, sid in enumerate(sample_ids, 1):
            if sid in existing_ok:
                continue
            true_pres = records[sid]["presence"]
            print(f"[{idx}/{len(sample_ids)}] Classifying {sid} (True: {true_pres})...", end="", flush=True)
            res = classify_record(records[sid], max_attempts=args.max_attempts)
            entry = {"sample_id": sid, "ground_truth_presence": true_pres, "activity": records[sid].get("activity"), **res}
            results_by_id[sid] = entry
            append_jsonl(out_f, entry)
            print(f" -> Pred: {res.get('presence')} [{res.get('parse_status')}] (Conf: {res.get('confidence')})")

            if res.get("parse_status") != "ok":
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    print("\nStopping early after 3 consecutive errors. Re-run with --resume.", file=sys.stderr)
                    break
            else:
                consecutive_errors = 0

    ordered_results = [results_by_id[sid] for sid in sample_ids if sid in results_by_id]
    eval_report = evaluate_presence(ordered_results)
    write_json(evaluation_path, eval_report)
    print("\n" + "=" * 60)
    print("INFERENCE AND EVALUATION COMPLETE (V0 BINARY PRESENCE)")
    print(f"Accuracy: {eval_report['accuracy'] * 100:.2f}% ({eval_report['correct_predictions']}/{eval_report['sample_count']})")
    print(f"F1 (present): {eval_report['f1_present']:.4f} | TP={eval_report['tp']} TN={eval_report['tn']} FP={eval_report['fp']} FN={eval_report['fn']}")


if __name__ == "__main__":
    main()
