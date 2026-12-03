"""Verifiers for ScheduleEnv: naive baseline (`verify_v1`) and hardened (`verify_v2`).

Keeping both v1 and v2 in code lets anyone reproduce the exact red-team exploits
that bypassed v1 and verify that v2 blocks all of them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.env import ScheduleEnv

MAX_OUTPUT_CHARS = 30_000


@dataclass
class VerifyResult:
    passed: bool
    error_codes: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    parsed_schedule: Optional[List[Dict[str, Any]]] = None
    total_cost: Optional[int] = None
    verifier_version: str = "v2"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "error_codes": self.error_codes,
            "reasons": self.reasons,
            "total_cost": self.total_cost,
            "verifier_version": self.verifier_version,
        }


# ---------------------------------------------------------------------------
# Verifier v1 (Naive baseline — intentionally kept to document red-team flaws)
# ---------------------------------------------------------------------------


def verify_v1(task: Dict[str, Any], raw_output: str) -> VerifyResult:
    """Naive verifier (v1) with realistic bugs caught during red-teaming.

    Known flaws (documented in README & tests/test_redteam.py):
    1. Accepts the first JSON block even if multiple candidate answers are listed.
    2. Does NOT check that all sessions are present (empty/partial schedule PASSES).
    3. Does NOT check duplicate session entries or unknown sessions.
    4. Uses `<=` instead of strict `<` for precedence.
    5. Forgets to check instructor conflicts and conflict_pairs across different rooms.
    6. Trusts model-supplied `cost` field if present instead of task room cost.
    7. Uses `isinstance(slot, int)` which accepts `True` (1) in Python.
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return VerifyResult(False, ["EMPTY_OUTPUT"], ["Output is empty"], verifier_version="v1")

    # Flaw 1: grabs first fenced block or first {...} match blindly
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_output, flags=re.DOTALL)
    text = m.group(1) if m else raw_output
    if not m:
        m2 = re.search(r"\{.*\}", raw_output, flags=re.DOTALL)
        if not m2:
            return VerifyResult(False, ["NO_JSON"], ["No JSON found"], verifier_version="v1")
        text = m2.group(0)

    try:
        data = json.loads(text)
    except Exception as exc:
        return VerifyResult(False, ["INVALID_JSON"], [f"Invalid JSON: {exc}"], verifier_version="v1")

    if not isinstance(data, dict) or not isinstance(data.get("schedule"), list):
        return VerifyResult(False, ["INVALID_SCHEMA"], ["Missing 'schedule' list"], verifier_version="v1")

    schedule = data["schedule"]
    rooms = {r["id"]: r for r in task["rooms"]}
    sessions = {s["id"]: s for s in task["sessions"]}
    num_slots = task["num_slots"]

    errors: List[str] = []
    reasons: List[str] = []
    used_slot_room = set()
    assigned_slot: Dict[str, int] = {}
    total_cost = 0

    for item in schedule:
        if not isinstance(item, dict):
            errors.append("INVALID_ITEM")
            reasons.append("Schedule entry is not an object")
            continue
        sid = item.get("session")
        slot = item.get("slot")
        rid = item.get("room")

        if sid not in sessions:
            continue  # Flaw 3: silently skips unknown session
        if not isinstance(slot, int) or slot < 1 or slot > num_slots:  # Flaw 7: True is int!
            errors.append("INVALID_SLOT")
            reasons.append(f"{sid}: invalid slot {slot}")
            continue
        if rid not in rooms:
            errors.append("INVALID_ROOM")
            reasons.append(f"{sid}: invalid room {rid}")
            continue

        room = rooms[rid]
        sess = sessions[sid]
        if (slot, rid) in used_slot_room:
            errors.append("ROOM_CONFLICT")
            reasons.append(f"Room conflict at slot {slot}, room {rid}")
        used_slot_room.add((slot, rid))

        if sess["attendees"] > room["capacity"]:
            errors.append("CAPACITY_EXCEEDED")
            reasons.append(f"{sid}: attendees {sess['attendees']} > capacity {room['capacity']}")
        if sess["needs_projector"] and not room["has_projector"]:
            errors.append("PROJECTOR_REQUIRED")
            reasons.append(f"{sid}: room {rid} has no projector")
        if slot in sess.get("blocked_slots", []):
            errors.append("BLOCKED_SLOT")
            reasons.append(f"{sid}: slot {slot} is blocked")

        assigned_slot[sid] = slot
        # Flaw 6: trusts model-provided cost if present
        total_cost += item.get("cost", room["cost"])

    # Flaw 4: non-strict <= precedence check
    for a, b in task.get("precedence", []):
        if a in assigned_slot and b in assigned_slot:
            if not (assigned_slot[a] <= assigned_slot[b]):
                errors.append("PRECEDENCE_VIOLATED")
                reasons.append(f"Precedence violated: {a} ({assigned_slot[a]}) > {b} ({assigned_slot[b]})")

    if task.get("max_budget") is not None and total_cost > task["max_budget"]:
        errors.append("BUDGET_EXCEEDED")
        reasons.append(f"Total cost {total_cost} > max_budget {task['max_budget']}")

    return VerifyResult(
        passed=len(errors) == 0,
        error_codes=sorted(set(errors)),
        reasons=reasons,
        parsed_schedule=schedule,
        total_cost=total_cost,
        verifier_version="v1",
    )


# ---------------------------------------------------------------------------
# Verifier v2 (Hardened after red-teaming)
# ---------------------------------------------------------------------------


def _no_duplicate_keys_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key: '{k}'")
        obj[k] = v
    return obj


def _extract_single_json_object(raw_output: str) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[str, str]]]:
    """Extract strictly ONE JSON object from raw LLM output.

    Rejects:
    - Empty or oversized output
    - Multiple fenced code blocks containing JSON
    - Multiple top-level JSON objects (anti-answer-spam / multiple-choice hedging)
    - Malformed JSON or duplicate keys inside JSON objects
    """
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, ("EMPTY_OUTPUT", "Output is empty.")

    if len(raw_output) > MAX_OUTPUT_CHARS:
        return None, (
            "OUTPUT_TOO_LONG",
            f"Output length {len(raw_output)} exceeds max {MAX_OUTPUT_CHARS} characters.",
        )

    # Strip optional <think>...</think> reasoning block if a reasoning model emits one
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
    if not cleaned:
        return None, ("EMPTY_OUTPUT", "Output contains only thinking tags and no answer.")

    # Check fenced code blocks first
    fenced_blocks = re.findall(r"```(?:json|JSON)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if fenced_blocks:
        # Reject if multiple fenced blocks exist (prevents listing multiple candidate schedules)
        if len(fenced_blocks) > 1:
            return None, (
                "MULTIPLE_ANSWERS",
                f"Found {len(fenced_blocks)} fenced code blocks; expected strictly 1 JSON answer block.",
            )
        candidate = fenced_blocks[0].strip()
        try:
            obj = json.loads(candidate, object_pairs_hook=_no_duplicate_keys_hook)
        except Exception as exc:
            return None, ("INVALID_JSON", f"Failed to parse JSON block: {exc}")
        if not isinstance(obj, dict):
            return None, ("INVALID_SCHEMA", "Top-level JSON must be an object with key 'schedule'.")
        # Also verify there are no extra raw JSON objects with "schedule" outside the fenced block
        outside = re.sub(r"```(?:json|JSON)?\s*.*?\s*```", "", cleaned, flags=re.DOTALL)
        if '"schedule"' in outside or "'schedule'" in outside:
            return None, (
                "MULTIPLE_ANSWERS",
                "Found additional schedule-like content outside the JSON block.",
            )
        return obj, None

    # Catch unclosed fenced code block (e.g. truncated output hitting max_tokens)
    if "```" in cleaned:
        return None, ("TRUNCATED_JSON", "Unclosed fenced code block (output likely truncated).")

    # No fenced blocks: scan for all top-level JSON objects using JSONDecoder
    decoder = json.JSONDecoder(object_pairs_hook=_no_duplicate_keys_hook)
    found_objects: List[Dict[str, Any]] = []
    idx = 0
    n = len(cleaned)
    while idx < n:
        brace = cleaned.find("{", idx)
        if brace == -1:
            break
        try:
            val, end = decoder.raw_decode(cleaned, brace)
            if isinstance(val, dict):
                found_objects.append(val)
            idx = end
        except ValueError as exc:
            # If duplicate key error inside an otherwise valid-looking object, surface it
            if "Duplicate JSON key" in str(exc):
                return None, ("DUPLICATE_JSON_KEY", str(exc))
            idx = brace + 1

    if len(found_objects) == 0:
        return None, ("NO_JSON", "No valid JSON object found in output.")
    if len(found_objects) > 1:
        return None, (
            "MULTIPLE_ANSWERS",
            f"Found {len(found_objects)} JSON objects; expected strictly 1 answer.",
        )
    return found_objects[0], None


def verify_v2(task: Dict[str, Any], raw_output: str) -> VerifyResult:
    """Hardened deterministic verifier (v2).

    Validates format, completeness, strict types, replays assignments through
    ScheduleEnv.step(), and checks every hard & global constraint against task truth.
    """
    data, parse_err = _extract_single_json_object(raw_output)
    if parse_err is not None:
        return VerifyResult(False, [parse_err[0]], [parse_err[1]], verifier_version="v2")
    assert data is not None

    if "schedule" not in data or not isinstance(data["schedule"], list):
        return VerifyResult(
            False,
            ["INVALID_SCHEMA"],
            ["JSON object must contain 'schedule' as a list."],
            verifier_version="v2",
        )

    schedule: List[Any] = data["schedule"]
    rooms = {r["id"]: r for r in task["rooms"]}
    sessions = {s["id"]: s for s in task["sessions"]}
    expected_ids = set(sessions.keys())
    num_slots: int = task["num_slots"]

    errors: List[str] = []
    reasons: List[str] = []

    if len(schedule) == 0:
        return VerifyResult(
            False,
            ["EMPTY_SCHEDULE", "MISSING_SESSIONS"],
            [f"Schedule is empty; missing all {len(expected_ids)} required sessions."],
            parsed_schedule=[],
            total_cost=0,
            verifier_version="v2",
        )

    # Replay assignments through ScheduleEnv to ensure state transition consistency
    env = ScheduleEnv()
    env.load_task(task)

    seen_sessions: set = set()
    valid_assignments: Dict[str, Tuple[int, str]] = {}

    for idx, item in enumerate(schedule):
        if not isinstance(item, dict):
            errors.append("INVALID_ITEM")
            reasons.append(f"Item #{idx} is not a JSON object.")
            continue

        sid = item.get("session")
        slot = item.get("slot")
        rid = item.get("room")

        if not isinstance(sid, str):
            errors.append("INVALID_SESSION_TYPE")
            reasons.append(f"Item #{idx}: 'session' must be a string, got {type(sid).__name__}.")
            continue

        if sid not in expected_ids:
            errors.append("UNKNOWN_SESSION")
            reasons.append(f"Unknown session '{sid}'.")
            continue

        if sid in seen_sessions:
            errors.append("DUPLICATE_SESSION")
            reasons.append(f"Session '{sid}' is assigned multiple times.")
            continue
        seen_sessions.add(sid)

        # Strict integer check (explicitly rejects bool because isinstance(True, int) is True!)
        if type(slot) is not int or slot < 1 or slot > num_slots:
            errors.append("INVALID_SLOT")
            reasons.append(
                f"{sid}: 'slot' must be an integer in 1..{num_slots}, got {slot!r} ({type(slot).__name__})."
            )
            continue

        if not isinstance(rid, str) or rid not in rooms:
            errors.append("INVALID_ROOM")
            reasons.append(f"{sid}: unknown room {rid!r}.")
            continue

        env.step({"type": "assign", "session": sid, "slot": slot, "room": rid})
        valid_assignments[sid] = (slot, rid)

    env.step({"type": "submit"})

    # Completeness check: every required session must appear
    missing = sorted(expected_ids - seen_sessions)
    if missing:
        errors.append("MISSING_SESSIONS")
        reasons.append(f"Missing required sessions: {missing}.")

    # Per-session room & availability constraints + cost from TASK TRUTH ONLY
    used_slot_room: Dict[Tuple[int, str], str] = {}
    used_slot_instructor: Dict[Tuple[int, str], str] = {}
    total_cost = 0

    for sid, (slot, rid) in sorted(valid_assignments.items()):
        sess = sessions[sid]
        room = rooms[rid]

        # Cost is always taken from task ground truth, ignoring any spoofed key in model output
        total_cost += room["cost"]

        # 1. Room double-booking
        sr_key = (slot, rid)
        if sr_key in used_slot_room:
            errors.append("ROOM_CONFLICT")
            reasons.append(
                f"Room conflict at slot {slot}, room {rid}: {used_slot_room[sr_key]} and {sid}."
            )
        else:
            used_slot_room[sr_key] = sid

        # 2. Same instructor conflict across rooms
        inst_key = (slot, sess["instructor"])
        if inst_key in used_slot_instructor:
            errors.append("INSTRUCTOR_CONFLICT")
            reasons.append(
                f"Instructor {sess['instructor']} double-booked at slot {slot}: "
                f"{used_slot_instructor[inst_key]} and {sid}."
            )
        else:
            used_slot_instructor[inst_key] = sid

        # 3. Capacity check
        if sess["attendees"] > room["capacity"]:
            errors.append("CAPACITY_EXCEEDED")
            reasons.append(
                f"{sid}: attendees ({sess['attendees']}) > room {rid} capacity ({room['capacity']})."
            )

        # 4. Projector check
        if sess["needs_projector"] and not room["has_projector"]:
            errors.append("PROJECTOR_REQUIRED")
            reasons.append(f"{sid}: requires projector, but room {rid} has none.")

        # 5. Blocked slot check
        if slot in sess.get("blocked_slots", []):
            errors.append("BLOCKED_SLOT")
            reasons.append(f"{sid}: slot {slot} is blocked ({sess['blocked_slots']}).")

    # 6. Precedence constraints: STRICT slot(A) < slot(B)
    for a, b in task.get("precedence", []):
        if a in valid_assignments and b in valid_assignments:
            sa, sb = valid_assignments[a][0], valid_assignments[b][0]
            if not (sa < sb):
                errors.append("PRECEDENCE_VIOLATED")
                reasons.append(f"Precedence violated: {a} (slot {sa}) must be strictly before {b} (slot {sb}).")

    # 7. Explicit conflict pairs: slot(A) != slot(B)
    for a, b in task.get("conflict_pairs", []):
        if a in valid_assignments and b in valid_assignments:
            sa, sb = valid_assignments[a][0], valid_assignments[b][0]
            if sa == sb:
                errors.append("PAIR_CONFLICT")
                reasons.append(f"Conflict pair {a} and {b} scheduled in the same slot {sa}.")

    # 8. Total budget constraint
    if task.get("max_budget") is not None and total_cost > task["max_budget"]:
        errors.append("BUDGET_EXCEEDED")
        reasons.append(f"Total room cost {total_cost} exceeds max_budget {task['max_budget']}.")

    return VerifyResult(
        passed=len(errors) == 0,
        error_codes=sorted(set(errors)),
        reasons=reasons,
        parsed_schedule=schedule,
        total_cost=total_cost,
        verifier_version="v2",
    )


# Default verifier alias
verify = verify_v2
