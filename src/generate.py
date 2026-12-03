"""Generate raw model rollouts on ScheduleEnv using Ollama (default) or OpenAI-compatible API.

Supports both single-turn (`--max-turns 1`) and interactive multi-turn environment
feedback (`--max-turns 2+`), where a failed draft receives structured constraint
violation feedback from `verify_v2` and the model may repair its schedule within
the turn budget.

Saves every raw rollout (full turn trajectory, prompt, task, latency, and v2
verification) to JSONL so metrics can be re-verified deterministically offline
via `src/filter_and_report.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.env import DIFFICULTY_PRESETS, format_prompt, generate_task
from src.verifier import VerifyResult, verify_v2

SYSTEM_PROMPT = (
    "You are a precise scheduling solver. Check all constraints carefully and finish with "
    "EXACTLY ONE valid JSON code block matching the requested schema."
)


def call_ollama_messages(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    think: bool,
    timeout: int,
    num_predict: int,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/api/chat"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    if think or "qwen3" in model.lower():
        payload["think"] = think
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    msg = body.get("message", {})
    return {
        "raw_output": msg.get("content", ""),
        "thinking": msg.get("thinking", ""),
        "latency_s": round(elapsed, 3),
        "eval_count": body.get("eval_count"),
        "prompt_eval_count": body.get("prompt_eval_count"),
    }


def call_openai_messages(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    timeout: int,
    num_predict: int,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": num_predict,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    content = body["choices"][0]["message"].get("content", "")
    usage = body.get("usage", {})
    return {
        "raw_output": content,
        "thinking": "",
        "latency_s": round(elapsed, 3),
        "eval_count": usage.get("completion_tokens"),
        "prompt_eval_count": usage.get("prompt_tokens"),
    }


def format_env_feedback(ver: VerifyResult) -> str:
    """Format environment verification feedback for a repair turn (never leaks solution)."""
    bullet_reasons = "\n".join(f"- {r}" for r in ver.reasons[:8])
    return (
        "Environment check FAILED with these constraint violations:\n"
        f"{bullet_reasons}\n"
        "Fix ALL listed issues without breaking other constraints. "
        "Output EXACTLY ONE corrected ```json ... ``` block with key 'schedule'."
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic scheduling rollouts.")
    parser.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--difficulty", choices=list(DIFFICULTY_PRESETS.keys()), default="lite")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--num-tasks", type=int, default=15)
    parser.add_argument("--k", type=int, default=4, help="Number of episodes per task")
    parser.add_argument("--max-turns", type=int, default=2, help="Max interaction turns per episode")
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--think", action="store_true", help="Enable model thinking mode (Ollama qwen3)")
    parser.add_argument("--num-predict", type=int, default=360)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", default="data/raw_rollouts.jsonl")
    parser.add_argument("--append", action="store_true", help="Append instead of overwriting output")
    args = parser.parse_args(argv)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    api_key = os.environ.get("OPENAI_API_KEY", "")

    total_runs = args.num_tasks * args.k
    done_runs = 0
    pass_count = 0
    turn1_pass_count = 0
    t_start = time.perf_counter()

    with out_path.open(mode, encoding="utf-8") as f:
        for seed in range(args.start_seed, args.start_seed + args.num_tasks):
            task = generate_task(seed=seed, difficulty=args.difficulty)
            prompt = format_prompt(task)
            task_passes = 0

            for attempt in range(args.k):
                done_runs += 1
                messages: List[Dict[str, str]] = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ]
                turns: List[Dict[str, Any]] = []
                total_latency = 0.0
                final_output = ""
                final_ver = VerifyResult(False, ["EMPTY_OUTPUT"], ["No turns executed"])
                turn_passed: Optional[int] = None
                api_error: Optional[str] = None

                for turn_idx in range(1, args.max_turns + 1):
                    try:
                        if args.backend == "ollama":
                            resp = call_ollama_messages(
                                base_url=args.base_url,
                                model=args.model,
                                messages=messages,
                                temperature=args.temperature,
                                think=args.think,
                                timeout=args.timeout,
                                num_predict=args.num_predict,
                            )
                        else:
                            resp = call_openai_messages(
                                base_url=args.base_url,
                                api_key=api_key,
                                model=args.model,
                                messages=messages,
                                temperature=args.temperature,
                                timeout=args.timeout,
                                num_predict=args.num_predict,
                            )
                    except (urllib.error.URLError, TimeoutError, Exception) as exc:
                        api_error = str(exc)
                        resp = {
                            "raw_output": "",
                            "thinking": "",
                            "latency_s": 0.0,
                            "eval_count": None,
                            "prompt_eval_count": None,
                        }

                    total_latency += resp["latency_s"]
                    out_text = resp["raw_output"]
                    ver = verify_v2(task, out_text)
                    final_output = out_text
                    final_ver = ver

                    turns.append(
                        {
                            "turn": turn_idx,
                            "raw_output": out_text,
                            "latency_s": resp["latency_s"],
                            "eval_count": resp["eval_count"],
                            "verify_v2": ver.to_dict(),
                        }
                    )
                    messages.append({"role": "assistant", "content": out_text})

                    if ver.passed:
                        turn_passed = turn_idx
                        break

                    if api_error is not None:
                        break

                    if turn_idx < args.max_turns:
                        fb = format_env_feedback(ver)
                        messages.append({"role": "user", "content": fb})

                if final_ver.passed:
                    pass_count += 1
                    task_passes += 1
                    if turn_passed == 1:
                        turn1_pass_count += 1

                record = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "seed": seed,
                    "difficulty": args.difficulty,
                    "attempt": attempt,
                    "model": args.model,
                    "backend": args.backend,
                    "temperature": args.temperature,
                    "max_turns": args.max_turns,
                    "turns_used": len(turns),
                    "turn_passed": turn_passed,
                    "think": args.think,
                    "task": task,
                    "prompt": prompt,
                    "raw_output": final_output,
                    "turns": turns,
                    "messages": messages,
                    "latency_s": round(total_latency, 3),
                    "api_error": api_error,
                    "verify_v2": final_ver.to_dict(),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()

                status = (
                    f"PASS(t{turn_passed})"
                    if final_ver.passed
                    else f"FAIL({','.join(final_ver.error_codes[:2])})"
                )
                print(
                    f"[{done_runs:3d}/{total_runs}] seed={seed:3d} try={attempt+1}/{args.k} "
                    f"turns={len(turns)} ({total_latency:4.1f}s) -> {status}",
                    flush=True,
                )

            print(
                f"  -> Task seed={seed}: {task_passes}/{args.k} PASS "
                f"(cumulative: {pass_count}/{done_runs} = {pass_count/done_runs:.1%}, "
                f"t1={turn1_pass_count}/{done_runs})",
                flush=True,
            )

    elapsed_total = time.perf_counter() - t_start
    print(
        f"\nDone {done_runs} episodes in {elapsed_total:.1f}s. "
        f"Overall pass rate: {pass_count}/{done_runs} ({pass_count/max(1, done_runs):.1%}), "
        f"turn-1 pass rate: {turn1_pass_count}/{done_runs} ({turn1_pass_count/max(1, done_runs):.1%}). "
        f"Saved to {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
