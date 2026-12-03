"""Constraint-based scheduling environment (`ScheduleEnv`).

Implements the 4 core environment components:
- reset(seed, difficulty): deterministically generates a solvable scheduling task & initial state
- actions: assign(session_id, slot, room), unassign(session_id), submit()
- step(action): applies an action to state and returns step feedback
- verify(state / raw_output): delegated to verifier.py
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.solver import find_min_budget, solve

DIFFICULTY_PRESETS: Dict[str, Dict[str, Any]] = {
    "lite": {
        "num_sessions": 3,
        "num_slots": 3,
        "num_rooms": 2,
        "num_instructors": 2,
        "num_precedence": 1,
        "num_conflicts": 0,
        "blocked_prob": 0.20,
        "budget_slack": 15,
    },
    "easy": {
        "num_sessions": 4,
        "num_slots": 4,
        "num_rooms": 2,
        "num_instructors": 3,
        "num_precedence": 1,
        "num_conflicts": 1,
        "blocked_prob": 0.20,
        "budget_slack": 15,
    },
    "medium": {
        "num_sessions": 5,
        "num_slots": 4,
        "num_rooms": 3,
        "num_instructors": 3,
        "num_precedence": 2,
        "num_conflicts": 1,
        "blocked_prob": 0.25,
        "budget_slack": 15,
    },
    "hard": {
        "num_sessions": 6,
        "num_slots": 5,
        "num_rooms": 3,
        "num_instructors": 3,
        "num_precedence": 3,
        "num_conflicts": 2,
        "blocked_prob": 0.35,
        "budget_slack": 10,
    },
}

INSTRUCTOR_NAMES = ["GV_An", "GV_Binh", "GV_Chi", "GV_Dung", "GV_Em"]
SLOT_LABELS = {
    1: "08:00-09:30",
    2: "09:45-11:15",
    3: "13:00-14:30",
    4: "14:45-16:15",
    5: "16:30-18:00",
    6: "18:15-19:45",
}


def generate_task(seed: int, difficulty: str = "medium") -> Dict[str, Any]:
    """Deterministically generate a verified-solvable scheduling task from `seed`."""
    if difficulty not in DIFFICULTY_PRESETS:
        raise ValueError(f"Unknown difficulty '{difficulty}'. Choose from {list(DIFFICULTY_PRESETS)}")

    cfg = DIFFICULTY_PRESETS[difficulty]
    rng = random.Random(seed)

    # Try sub-draws deterministically until solver confirms solvability
    for attempt in range(200):
        sub_rng = random.Random(rng.randint(0, 10**9) + attempt)
        num_sessions = cfg["num_sessions"]
        num_slots = cfg["num_slots"]
        num_rooms = cfg["num_rooms"]

        # Rooms: mix of cheap small rooms, medium rooms, and expensive large rooms with projector
        room_templates = [
            {"id": "R1", "capacity": 20, "has_projector": False, "cost": 10},
            {"id": "R2", "capacity": 35, "has_projector": True, "cost": 20},
            {"id": "R3", "capacity": 60, "has_projector": True, "cost": 35},
            {"id": "R4", "capacity": 45, "has_projector": False, "cost": 15},
        ]
        rooms = [dict(r) for r in room_templates[:num_rooms]]
        # Slightly vary room costs/capacities per seed while preserving trade-offs
        for r in rooms:
            r["cost"] += sub_rng.choice([0, 5])

        instructors = INSTRUCTOR_NAMES[: cfg["num_instructors"]]
        sessions: List[Dict[str, Any]] = []
        for idx in range(1, num_sessions + 1):
            sid = f"T{idx}"
            max_cap = max(r["capacity"] for r in rooms)
            if num_rooms == 2:
                attendees = sub_rng.choice([10, 15, 18, 25, 30])
            else:
                attendees = sub_rng.choice([12, 18, 25, 32, 45, 55])
            if attendees > max_cap:
                attendees = max_cap
            needs_projector = sub_rng.random() < 0.45
            # Choose 0..2 blocked slots
            blocked_slots = sorted(
                s for s in range(1, num_slots + 1) if sub_rng.random() < cfg["blocked_prob"]
            )
            if len(blocked_slots) >= num_slots - 1:
                blocked_slots = blocked_slots[: max(1, num_slots - 2)]
            sessions.append(
                {
                    "id": sid,
                    "instructor": sub_rng.choice(instructors),
                    "attendees": attendees,
                    "needs_projector": needs_projector,
                    "blocked_slots": blocked_slots,
                }
            )

        # Generate acyclic precedence pairs (Ti -> Tj where i < j in a random topological order)
        topo = [s["id"] for s in sessions]
        sub_rng.shuffle(topo)
        all_prec_candidates = [
            (topo[i], topo[j]) for i in range(len(topo)) for j in range(i + 1, len(topo))
        ]
        sub_rng.shuffle(all_prec_candidates)
        precedence = [list(p) for p in all_prec_candidates[: cfg["num_precedence"]]]

        # Generate extra conflict pairs (sessions with different instructors that cannot share a slot)
        prec_set = {tuple(p) for p in precedence} | {(p[1], p[0]) for p in precedence}
        conflict_candidates = []
        for i in range(len(sessions)):
            for j in range(i + 1, len(sessions)):
                s1, s2 = sessions[i], sessions[j]
                if s1["instructor"] != s2["instructor"] and (s1["id"], s2["id"]) not in prec_set:
                    conflict_candidates.append([s1["id"], s2["id"]])
        sub_rng.shuffle(conflict_candidates)
        conflict_pairs = conflict_candidates[: cfg["num_conflicts"]]

        task: Dict[str, Any] = {
            "seed": seed,
            "difficulty": difficulty,
            "num_slots": num_slots,
            "slot_labels": {str(k): SLOT_LABELS[k] for k in range(1, num_slots + 1)},
            "rooms": rooms,
            "sessions": sessions,
            "precedence": precedence,
            "conflict_pairs": conflict_pairs,
            "max_budget": None,
        }

        min_cost = find_min_budget(task)
        if min_cost is None:
            continue

        # Set tight budget: min_cost + slack (ensures naive always-pick-biggest-room fails!)
        max_possible_cost = num_sessions * max(r["cost"] for r in rooms)
        target_budget = min_cost + cfg["budget_slack"]
        # Ensure budget actually constrains room choices when possible
        if target_budget >= max_possible_cost and max_possible_cost > min_cost:
            target_budget = max(min_cost, max_possible_cost - 5)

        task["max_budget"] = target_budget
        task["reference_min_cost"] = min_cost

        # Double-check final task has a valid solution
        if solve(task) is not None:
            return task

    raise RuntimeError(f"Failed to generate a solvable task for seed={seed}, difficulty={difficulty}")


def format_prompt(task: Dict[str, Any]) -> str:
    """Format a scheduling task into a concise, self-contained prompt for an LLM."""
    rooms_lines = [
        f"- {r['id']}: cap={r['capacity']}, proj={'yes' if r['has_projector'] else 'no'}, cost={r['cost']}"
        for r in task["rooms"]
    ]
    sessions_lines = []
    all_slots = list(range(1, task["num_slots"] + 1))
    for s in task["sessions"]:
        blocked = set(s["blocked_slots"])
        allowed = [sl for sl in all_slots if sl not in blocked]
        sessions_lines.append(
            f"- {s['id']}: inst={s['instructor']}, att={s['attendees']}, "
            f"proj={'yes' if s['needs_projector'] else 'no'}, allowed_slots={allowed}"
        )
    prec_str = (
        "; ".join(f"{a} must be strictly EARLIER than {b} (slot({a}) < slot({b}))" for a, b in task["precedence"])
        if task["precedence"]
        else "none"
    )
    conf_str = (
        ", ".join(f"{a}!={b}" for a, b in task["conflict_pairs"])
        if task["conflict_pairs"]
        else "none"
    )

    session_ids = ", ".join(s["id"] for s in task["sessions"])
    room_ids = ", ".join(r["id"] for r in task["rooms"])
    return (
        "Example (2 sessions, rooms R1/R2):\n"
        "Reasoning:\n"
        "- X2 (att=30, proj=yes, allowed_slots=[1, 3]) -> needs R2 (cap=35, proj=yes, cost=25). Pick slot 1.\n"
        "- X1 (att=15, proj=no, allowed_slots=[2, 3]) -> fits R1 (cap=20, cost=10). Since X2<X1, pick slot 2.\n"
        "- Check: rooms/instructors no conflict, X2(1)<X1(2), cost 25+10=35 <= 40.\n"
        '```json\n{"schedule": [{"session": "X1", "slot": 2, "room": "R1"}, {"session": "X2", "slot": 1, "room": "R2"}]}\n```\n\n'
        f"Now solve this task. Assign ALL sessions ({session_ids}) to slots 1..{task['num_slots']} and rooms ({room_ids}).\n"
        f"Rooms:\n" + "\n".join(rooms_lines) + "\n"
        f"Sessions:\n" + "\n".join(sessions_lines) + "\n"
        f"Precedence: {prec_str}\n"
        f"No-same-slot pairs: {conf_str}\n"
        f"Max total room cost: {task['max_budget']}\n"
        f"Rules: use ONLY room IDs ({room_ids}); assign every session once; no duplicate (slot, room); "
        "same instructor cannot teach two sessions in the same slot; att <= cap; if proj=yes then room must have proj=yes; "
        "each session's slot MUST be in its allowed_slots; total room cost <= max budget.\n"
        "Write brief 'Reasoning:' (assign constrained/precedence sessions first), then output EXACTLY ONE ```json ... ``` block with key 'schedule'."
    )


@dataclass
class ScheduleEnv:
    """Stateful scheduling environment with reset / step / reference_solution."""

    task: Optional[Dict[str, Any]] = None
    assignments: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    submitted: bool = False

    def reset(self, seed: int, difficulty: str = "medium") -> Dict[str, Any]:
        """Reset environment with a deterministic task generated from `seed`."""
        self.task = generate_task(seed=seed, difficulty=difficulty)
        self.assignments = {}
        self.history = []
        self.submitted = False
        return self.get_state()

    def load_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Load an explicit task dict (useful for custom/unsolvable/red-team tests)."""
        self.task = task
        self.assignments = {}
        self.history = []
        self.submitted = False
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        """Return a serializable snapshot of the current environment state."""
        return {
            "task_seed": self.task["seed"] if self.task else None,
            "assignments": {k: dict(v) for k, v in self.assignments.items()},
            "steps": len(self.history),
            "submitted": self.submitted,
        }

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, Dict[str, Any]]:
        """Execute an action: assign, unassign, or submit.

        Supported actions:
            {"type": "assign", "session": "T1", "slot": 1, "room": "R1"}
            {"type": "unassign", "session": "T1"}
            {"type": "submit"}
        """
        if self.task is None:
            raise RuntimeError("Call reset() or load_task() before step().")
        if self.submitted:
            return self.get_state(), True, {"ok": False, "error": "Episode already submitted"}

        act_type = action.get("type")
        self.history.append(dict(action))

        if act_type == "assign":
            sid = action.get("session")
            slot = action.get("slot")
            room = action.get("room")
            if not isinstance(sid, str):
                return self.get_state(), False, {"ok": False, "error": "Invalid session id"}
            self.assignments[sid] = {"slot": slot, "room": room}
            return self.get_state(), False, {"ok": True}

        if act_type == "unassign":
            sid = action.get("session")
            removed = self.assignments.pop(sid, None)
            return self.get_state(), False, {"ok": removed is not None}

        if act_type == "submit":
            self.submitted = True
            return self.get_state(), True, {"ok": True}

        return self.get_state(), False, {"ok": False, "error": f"Unknown action type: {act_type}"}

    def reference_solution(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """Compute a valid reference schedule using the exact CSP solver."""
        if self.task is None:
            raise RuntimeError("Call reset() or load_task() first.")
        return solve(self.task)

    def format_reference_output(self) -> Optional[str]:
        """Format reference solution as a model output JSON string."""
        sol = self.reference_solution()
        if sol is None:
            return None
        items = [
            {"session": sid, "slot": sol[sid]["slot"], "room": sol[sid]["room"]}
            for sid in sorted(sol.keys())
        ]
        return "```json\n" + json.dumps({"schedule": items}, ensure_ascii=False) + "\n```"
