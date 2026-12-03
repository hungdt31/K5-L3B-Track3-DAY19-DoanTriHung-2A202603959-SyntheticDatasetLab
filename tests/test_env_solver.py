"""Unit tests for ScheduleEnv, determinism, reference solver, and unsolvable task detection."""

from __future__ import annotations

import json
import unittest

from src.env import ScheduleEnv, format_prompt, generate_task
from src.solver import solve
from src.verifier import verify_v2


class TestEnvAndSolver(unittest.TestCase):
    def test_determinism_same_seed_same_task(self) -> None:
        t1 = generate_task(seed=42, difficulty="medium")
        t2 = generate_task(seed=42, difficulty="medium")
        self.assertEqual(t1, t2)

    def test_reference_solutions_always_pass_verifier(self) -> None:
        for difficulty in ("easy", "medium", "hard"):
            for seed in range(10):
                env = ScheduleEnv()
                env.reset(seed=seed, difficulty=difficulty)
                ref_output = env.format_reference_output()
                self.assertIsNotNone(ref_output, f"No reference solution for {difficulty} seed={seed}")
                res = verify_v2(env.task, ref_output)
                self.assertTrue(
                    res.passed,
                    f"Reference solution failed verifier for {difficulty} seed={seed}: {res.reasons}",
                )

    def test_env_step_api_and_submit(self) -> None:
        env = ScheduleEnv()
        state = env.reset(seed=0, difficulty="easy")
        self.assertEqual(state["steps"], 0)
        self.assertFalse(state["submitted"])

        sol = env.reference_solution()
        assert sol is not None
        for sid, assign in sol.items():
            state, done, info = env.step(
                {"type": "assign", "session": sid, "slot": assign["slot"], "room": assign["room"]}
            )
            self.assertTrue(info["ok"])
            self.assertFalse(done)

        # Test unassign + re-assign
        first_sid = next(iter(sol))
        state, done, info = env.step({"type": "unassign", "session": first_sid})
        self.assertTrue(info["ok"])
        self.assertNotIn(first_sid, state["assignments"])

        state, done, info = env.step(
            {
                "type": "assign",
                "session": first_sid,
                "slot": sol[first_sid]["slot"],
                "room": sol[first_sid]["room"],
            }
        )
        self.assertTrue(info["ok"])

        state, done, info = env.step({"type": "submit"})
        self.assertTrue(done)
        self.assertTrue(state["submitted"])

    def test_unsolvable_task_detected_by_solver(self) -> None:
        # Deliberately broken task: 3 sessions all require slot 1 only, with only 2 rooms
        broken_task = {
            "seed": -1,
            "difficulty": "broken",
            "num_slots": 2,
            "rooms": [
                {"id": "R1", "capacity": 50, "has_projector": True, "cost": 10},
                {"id": "R2", "capacity": 50, "has_projector": True, "cost": 10},
            ],
            "sessions": [
                {"id": "T1", "instructor": "GV_An", "attendees": 10, "needs_projector": False, "blocked_slots": [2]},
                {"id": "T2", "instructor": "GV_Binh", "attendees": 10, "needs_projector": False, "blocked_slots": [2]},
                {"id": "T3", "instructor": "GV_Chi", "attendees": 10, "needs_projector": False, "blocked_slots": [2]},
            ],
            "precedence": [],
            "conflict_pairs": [],
            "max_budget": 100,
        }
        self.assertIsNone(solve(broken_task))

    def test_prompt_contains_key_info(self) -> None:
        task = generate_task(seed=7, difficulty="medium")
        prompt = format_prompt(task)
        self.assertIn(str(task["max_budget"]), prompt)
        for s in task["sessions"]:
            self.assertIn(s["id"], prompt)


if __name__ == "__main__":
    unittest.main()
