"""Deterministic offline re-verification, deduplication, dataset export, and reporting.

Anyone can run `python3 -m src.filter_and_report` without a GPU or Ollama to
independently re-verify `data/raw_rollouts.jsonl`, regenerate all dataset splits,
and reproduce every number reported in README.md.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.env import generate_task
from src.verifier import verify_v1, verify_v2


def canonical_schedule_key(parsed_schedule: Optional[List[Dict[str, Any]]]) -> Optional[str]:
    """Canonical representation of a valid schedule for semantic deduplication."""
    if not parsed_schedule:
        return None
    pairs = sorted(
        (str(item.get("session")), item.get("slot"), str(item.get("room")))
        for item in parsed_schedule
        if isinstance(item, dict)
    )
    return json.dumps(pairs, ensure_ascii=False)


def run_pipeline(
    input_path: Path,
    out_dir: Path,
    rejected_sample_limit: int = 0,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    records: List[Dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    rejected_rows: List[Dict[str, Any]] = []

    seen_sft_keys: set = set()
    by_task: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)

    error_code_counts: Counter = Counter()
    v1_pass_count = 0
    v2_pass_count = 0
    v1_false_pass_vs_v2 = 0
    total_llm_turns = 0
    v1_false_pass_all_turns = 0
    turn1_pass_count = 0
    repair_pass_count = 0
    duplicate_pass_count = 0
    total_latency = 0.0
    models_used: Counter = Counter()
    difficulties_used: Counter = Counter()

    for idx, rec in enumerate(records):
        seed = rec["seed"]
        difficulty = rec["difficulty"]
        # Reconstruct task deterministically from seed+difficulty to guarantee integrity
        task = generate_task(seed=seed, difficulty=difficulty)
        raw_output = rec.get("raw_output", "")

        turns = rec.get("turns") or []
        if turns:
            total_llm_turns += len(turns)
            for t in turns:
                t_out = t.get("raw_output", "")
                if verify_v1(task, t_out).passed and not verify_v2(task, t_out).passed:
                    v1_false_pass_all_turns += 1
        else:
            total_llm_turns += 1
            if verify_v1(task, raw_output).passed and not verify_v2(task, raw_output).passed:
                v1_false_pass_all_turns += 1

        res_v1 = verify_v1(task, raw_output)
        res_v2 = verify_v2(task, raw_output)

        if res_v1.passed:
            v1_pass_count += 1
        if res_v2.passed:
            v2_pass_count += 1
            if turns:
                first_turn_ver = verify_v2(task, turns[0].get("raw_output", ""))
                if first_turn_ver.passed:
                    turn1_pass_count += 1
                else:
                    repair_pass_count += 1
            else:
                turn1_pass_count += 1
        if res_v1.passed and not res_v2.passed:
            v1_false_pass_vs_v2 += 1

        models_used[rec.get("model", "unknown")] += 1
        difficulties_used[difficulty] += 1
        total_latency += float(rec.get("latency_s") or 0.0)

        enriched = {
            "rollout_index": idx,
            "seed": seed,
            "difficulty": difficulty,
            "attempt": rec.get("attempt"),
            "model": rec.get("model"),
            "temperature": rec.get("temperature"),
            "think": rec.get("think"),
            "prompt": rec["prompt"],
            "raw_output": raw_output,
            "passed_v2": res_v2.passed,
            "passed_v1": res_v1.passed,
            "error_codes": res_v2.error_codes,
            "reasons": res_v2.reasons,
            "total_cost": res_v2.total_cost,
            "max_budget": task["max_budget"],
            "reference_min_cost": task.get("reference_min_cost"),
            "canonical_key": canonical_schedule_key(res_v2.parsed_schedule) if res_v2.passed else None,
        }
        by_task[(difficulty, seed)].append(enriched)

        if res_v2.passed:
            dedupe_key = (difficulty, seed, enriched["canonical_key"])
            if dedupe_key in seen_sft_keys:
                duplicate_pass_count += 1
            else:
                seen_sft_keys.add(dedupe_key)
                sft_rows.append(
                    {
                        "id": f"{difficulty}_seed{seed}_try{rec.get('attempt')}",
                        "seed": seed,
                        "difficulty": difficulty,
                        "model": rec.get("model"),
                        "turns_used": rec.get("turns_used", 1),
                        "prompt": rec["prompt"],
                        "completion": raw_output,
                        "messages": rec.get("messages"),
                        "parsed_schedule": res_v2.parsed_schedule,
                        "total_cost": res_v2.total_cost,
                        "max_budget": task["max_budget"],
                        "verifier": "v2",
                    }
                )
        else:
            for code in res_v2.error_codes:
                error_code_counts[code] += 1
            rejected_rows.append(
                {
                    "id": f"{difficulty}_seed{seed}_try{rec.get('attempt')}",
                    "seed": seed,
                    "difficulty": difficulty,
                    "model": rec.get("model"),
                    "prompt": rec["prompt"],
                    "raw_output": raw_output,
                    "passed_v1": res_v1.passed,
                    "error_codes": res_v2.error_codes,
                    "reasons": res_v2.reasons,
                    "verifier": "v2",
                }
            )

    # Task-level analysis & DPO preference pair construction
    tasks_all_pass = 0
    tasks_all_fail = 0
    tasks_mixed = 0
    tasks_with_at_least_one_pass = 0

    for (difficulty, seed), items in sorted(by_task.items()):
        passes = [x for x in items if x["passed_v2"]]
        fails = [x for x in items if not x["passed_v2"]]
        if passes:
            tasks_with_at_least_one_pass += 1
        if len(passes) == len(items):
            tasks_all_pass += 1
        elif len(fails) == len(items):
            tasks_all_fail += 1
        else:
            tasks_mixed += 1
            # Pick best-cost PASS as chosen, and first FAIL as rejected
            best_pass = min(passes, key=lambda x: (x["total_cost"] if x["total_cost"] is not None else 10**9))
            first_fail = fails[0]
            dpo_rows.append(
                {
                    "id": f"{difficulty}_seed{seed}",
                    "seed": seed,
                    "difficulty": difficulty,
                    "prompt": best_pass["prompt"],
                    "chosen": best_pass["raw_output"],
                    "rejected": first_fail["raw_output"],
                    "chosen_cost": best_pass["total_cost"],
                    "rejected_error_codes": first_fail["error_codes"],
                    "rejected_reasons": first_fail["reasons"],
                }
            )

    # Write dataset artifacts
    sft_path = out_dir / "dataset_sft.jsonl"
    dpo_path = out_dir / "dataset_dpo.jsonl"
    rej_path = out_dir / "rejected_samples.jsonl"
    metrics_path = out_dir / "metrics.json"

    with sft_path.open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with dpo_path.open("w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows_to_write_rej = rejected_rows[:rejected_sample_limit] if rejected_sample_limit > 0 else rejected_rows
    with rej_path.open("w", encoding="utf-8") as f:
        for row in rows_to_write_rej:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_rollouts = len(records)
    total_tasks = len(by_task)
    metrics: Dict[str, Any] = {
        "input_file": str(input_path),
        "models": dict(models_used),
        "difficulties": dict(difficulties_used),
        "total_tasks": total_tasks,
        "total_rollouts": total_rollouts,
        "total_llm_turns": total_llm_turns,
        "avg_rollouts_per_task": round(total_rollouts / max(1, total_tasks), 2),
        "v2_pass_rollouts": v2_pass_count,
        "v2_fail_rollouts": total_rollouts - v2_pass_count,
        "v2_pass_rate": round(v2_pass_count / max(1, total_rollouts), 4),
        "turn1_pass_rollouts": turn1_pass_count,
        "repair_turn_pass_rollouts": repair_pass_count,
        "v1_pass_rollouts": v1_pass_count,
        "v1_false_passes_final_turn": v1_false_pass_vs_v2,
        "v1_false_passes_across_all_turns": v1_false_pass_all_turns,
        "sft_kept_after_dedupe": len(sft_rows),
        "duplicate_passes_removed": duplicate_pass_count,
        "tasks_with_at_least_one_pass": tasks_with_at_least_one_pass,
        "tasks_mixed_pass_and_fail": tasks_mixed,
        "tasks_all_pass": tasks_all_pass,
        "tasks_all_fail": tasks_all_fail,
        "dpo_pairs_generated": len(dpo_rows),
        "rejected_samples_saved": len(rows_to_write_rej),
        "avg_latency_s": round(total_latency / max(1, total_rollouts), 3),
        "error_code_breakdown": dict(error_code_counts.most_common()),
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Re-verify raw rollouts and build dataset splits.")
    parser.add_argument("--input", default="data/raw_rollouts.jsonl")
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args(argv)

    metrics = run_pipeline(Path(args.input), Path(args.out_dir))
    print("=== LAB 19 DATASET REPORT (Re-verified with Verifier v2) ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
