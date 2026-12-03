"""Exact CSP backtracking reference solver for ScheduleTask.

Used to:
1. Guarantee that generated tasks are solvable (detect broken/unsolvable tasks).
2. Compute minimum feasible budget so the budget constraint is genuinely tight.
3. Provide a ground-truth reference schedule for sanity-checking the verifier.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def find_solutions(
    task: Dict[str, Any],
    max_solutions: int = 1,
    optimize_budget: bool = False,
    max_nodes: int = 50_000,
) -> Tuple[Optional[Dict[str, Dict[str, Any]]], Optional[int]]:
    """Solve the scheduling CSP using backtracking with constraint propagation.

    Returns:
        (best_assignment, best_cost) where assignment maps session_id -> {"slot": int, "room": str},
        or (None, None) if unsolvable (or node limit exceeded).
    """
    sessions: List[Dict[str, Any]] = task["sessions"]
    rooms: List[Dict[str, Any]] = task["rooms"]
    num_slots: int = task["num_slots"]
    max_budget: Optional[int] = task.get("max_budget")

    room_by_id = {r["id"]: r for r in rooms}
    # Sort rooms by ascending cost so first feasible solution tends to be cheap
    sorted_rooms = sorted(rooms, key=lambda r: (r["cost"], r["id"]))

    # Build precedence maps: A must be strictly before B -> slot(A) < slot(B)
    must_before: Dict[str, List[str]] = {s["id"]: [] for s in sessions}
    must_after: Dict[str, List[str]] = {s["id"]: [] for s in sessions}
    for a, b in task.get("precedence", []):
        must_before[a].append(b)
        must_after[b].append(a)

    # Conflict pairs (sessions that cannot share the same slot)
    conflict_map: Dict[str, set] = {s["id"]: set() for s in sessions}
    for a, b in task.get("conflict_pairs", []):
        conflict_map[a].add(b)
        conflict_map[b].add(a)
    # Same instructor implies slot conflict
    for i, s1 in enumerate(sessions):
        for s2 in sessions[i + 1 :]:
            if s1["instructor"] == s2["instructor"]:
                conflict_map[s1["id"]].add(s2["id"])
                conflict_map[s2["id"]].add(s1["id"])

    # Precompute valid (slot, room_id) domains per session
    domains: Dict[str, List[Tuple[int, str, int]]] = {}
    for s in sessions:
        blocked = set(s.get("blocked_slots", []))
        dom: List[Tuple[int, str, int]] = []
        for slot in range(1, num_slots + 1):
            if slot in blocked:
                continue
            for r in sorted_rooms:
                if r["capacity"] < s["attendees"]:
                    continue
                if s["needs_projector"] and not r["has_projector"]:
                    continue
                dom.append((slot, r["id"], r["cost"]))
        if not dom:
            return None, None
        domains[s["id"]] = dom

    # Order variables by Most Constrained Variable (smallest domain, then most constraints)
    order = sorted(
        [s["id"] for s in sessions],
        key=lambda sid: (
            len(domains[sid]),
            -(len(must_before[sid]) + len(must_after[sid]) + len(conflict_map[sid])),
            sid,
        ),
    )

    # Minimum possible remaining cost lower bound for branch-and-bound pruning
    min_session_cost = {sid: min(c for _, _, c in domains[sid]) for sid in order}
    suffix_min_cost = [0] * (len(order) + 1)
    for i in range(len(order) - 1, -1, -1):
        suffix_min_cost[i] = suffix_min_cost[i + 1] + min_session_cost[order[i]]

    assignment: Dict[str, Tuple[int, str]] = {}
    used_slot_room: set = set()
    best_assignment: Optional[Dict[str, Dict[str, Any]]] = None
    best_cost: Optional[int] = None
    solutions_found = 0
    nodes = 0

    def backtrack(idx: int, current_cost: int) -> bool:
        nonlocal best_assignment, best_cost, solutions_found, nodes
        nodes += 1
        if nodes > max_nodes:
            return True  # stop search

        # Budget bound check
        budget_limit = max_budget
        if optimize_budget and best_cost is not None:
            cand_limit = best_cost - 1
            budget_limit = cand_limit if budget_limit is None else min(budget_limit, cand_limit)

        if budget_limit is not None and current_cost + suffix_min_cost[idx] > budget_limit:
            return False

        if idx == len(order):
            best_cost = current_cost
            best_assignment = {
                sid: {"slot": slot, "room": rid} for sid, (slot, rid) in assignment.items()
            }
            solutions_found += 1
            if not optimize_budget and solutions_found >= max_solutions:
                return True
            return False

        sid = order[idx]
        for slot, rid, cost in domains[sid]:
            if (slot, rid) in used_slot_room:
                continue
            if budget_limit is not None and current_cost + cost + suffix_min_cost[idx + 1] > budget_limit:
                continue

            # Check conflict pairs (includes same-instructor conflicts)
            conflict = False
            for other in conflict_map[sid]:
                if other in assignment and assignment[other][0] == slot:
                    conflict = True
                    break
            if conflict:
                continue

            # Check precedence: sid < b
            for b in must_before[sid]:
                if b in assignment and not (slot < assignment[b][0]):
                    conflict = True
                    break
            if conflict:
                continue

            # Check precedence: a < sid
            for a in must_after[sid]:
                if a in assignment and not (assignment[a][0] < slot):
                    conflict = True
                    break
            if conflict:
                continue

            assignment[sid] = (slot, rid)
            used_slot_room.add((slot, rid))
            stop = backtrack(idx + 1, current_cost + cost)
            used_slot_room.remove((slot, rid))
            del assignment[sid]
            if stop:
                return True

        return False

    backtrack(0, 0)
    return best_assignment, best_cost


def solve(task: Dict[str, Any]) -> Optional[Dict[str, Dict[str, Any]]]:
    """Return a valid reference schedule for `task`, or None if unsolvable."""
    sol, _ = find_solutions(task, max_solutions=1, optimize_budget=False)
    return sol


def find_min_budget(task: Dict[str, Any]) -> Optional[int]:
    """Return the minimum possible total room cost for a valid schedule, or None if unsolvable."""
    task_no_cap = dict(task)
    task_no_cap["max_budget"] = None
    _, min_cost = find_solutions(task_no_cap, optimize_budget=True)
    return min_cost
