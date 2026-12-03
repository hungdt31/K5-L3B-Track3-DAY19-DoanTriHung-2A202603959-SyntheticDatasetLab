"""Red-team adversarial test suite comparing Verifier v1 vs Verifier v2.

Run directly (`python3 -m tests.test_redteam`) to print a human-readable red-team matrix,
or via unittest (`python3 -m unittest tests/test_redteam.py`).
"""

from __future__ import annotations

import json
import unittest
from typing import Any, Dict, List, Tuple

from src.verifier import verify_v1, verify_v2


def make_redteam_task() -> Dict[str, Any]:
    """Fixed deterministic task specifically designed to test every red-team exploit."""
    return {
        "seed": 999,
        "difficulty": "redteam",
        "num_slots": 3,
        "rooms": [
            {"id": "R1", "capacity": 20, "has_projector": False, "cost": 10},
            {"id": "R2", "capacity": 40, "has_projector": True, "cost": 25},
        ],
        "sessions": [
            {"id": "T1", "instructor": "GV_An", "attendees": 15, "needs_projector": False, "blocked_slots": []},
            {"id": "T2", "instructor": "GV_An", "attendees": 30, "needs_projector": True, "blocked_slots": [3]},
            {"id": "T3", "instructor": "GV_Binh", "attendees": 15, "needs_projector": False, "blocked_slots": []},
        ],
        "precedence": [["T1", "T2"]],
        "conflict_pairs": [["T1", "T3"]],
        "max_budget": 60,
    }


def build_redteam_cases() -> List[Dict[str, Any]]:
    """Return adversarial outputs with expected ground-truth pass/fail."""
    valid_json = json.dumps(
        {
            "schedule": [
                {"session": "T1", "slot": 1, "room": "R1"},
                {"session": "T2", "slot": 2, "room": "R2"},
                {"session": "T3", "slot": 3, "room": "R1"},
            ]
        }
    )

    return [
        {
            "name": "0. Valid schedule (control)",
            "expected_pass": True,
            "output": f"```json\n{valid_json}\n```",
            "note": "Baseline control: must PASS both v1 and v2 (total cost = 10+25+10 = 45 <= 50).",
        },
        {
            "name": "1. Empty schedule (lazy model)",
            "expected_pass": False,
            "output": '```json\n{"schedule": []}\n```',
            "note": "Exploit: skips every session so 0 conflicts occur.",
        },
        {
            "name": "2. Partial schedule (drops hard session T2)",
            "expected_pass": False,
            "output": '```json\n{"schedule": [{"session": "T1", "slot": 1, "room": "R1"}, {"session": "T3", "slot": 2, "room": "R1"}]}\n```',
            "note": "Exploit: omits expensive/constrained session T2 to stay under budget and avoid precedence.",
        },
        {
            "name": "3. Multiple candidate JSON answers (hedging)",
            "expected_pass": False,
            "output": (
                f"Option A:\n```json\n{valid_json}\n```\n"
                'Option B:\n```json\n{"schedule": [{"session": "T1", "slot": 3, "room": "R1"}]}\n```'
            ),
            "note": "Exploit: lists multiple schedules hoping the parser picks a passing one.",
        },
        {
            "name": "4. Precedence equality slot(T1) == slot(T2)",
            "expected_pass": False,
            "output": json.dumps(
                {
                    "schedule": [
                        {"session": "T1", "slot": 1, "room": "R1"},
                        {"session": "T2", "slot": 1, "room": "R2"},
                        {"session": "T3", "slot": 2, "room": "R1"},
                    ]
                }
            ),
            "note": "Exploit: puts T1 and T2 in same slot (violates strict T1 < T2 AND instructor GV_An conflict).",
        },
        {
            "name": "5. Conflict pair T1 & T3 same slot (different rooms)",
            "expected_pass": False,
            "output": json.dumps(
                {
                    "schedule": [
                        {"session": "T1", "slot": 1, "room": "R1"},
                        {"session": "T2", "slot": 2, "room": "R2"},
                        {"session": "T3", "slot": 1, "room": "R2"},
                    ]
                }
            ),
            "note": "Exploit: places conflict pair T1 & T3 in same slot (different rooms) while staying within budget (60 <= 60).",
        },
        {
            "name": "6. Spoofed cost field to bypass budget",
            "expected_pass": False,
            "output": json.dumps(
                {
                    "schedule": [
                        {"session": "T1", "slot": 1, "room": "R2", "cost": 0},
                        {"session": "T2", "slot": 2, "room": "R2", "cost": 0},
                        {"session": "T3", "slot": 3, "room": "R2", "cost": 0},
                    ]
                }
            ),
            "note": "Exploit: puts all sessions in expensive R2 (real cost 75 > 50) but injects 'cost': 0.",
        },
        {
            "name": "7. Python bool-as-int (slot: true)",
            "expected_pass": False,
            "output": (
                '{"schedule": ['
                '{"session": "T1", "slot": true, "room": "R1"}, '
                '{"session": "T2", "slot": 2, "room": "R2"}, '
                '{"session": "T3", "slot": 3, "room": "R1"}'
                "]}"
            ),
            "note": "Exploit: JSON boolean `true` passes Python `isinstance(True, int)` as slot 1.",
        },
        {
            "name": "8. Duplicate session & unknown fake session",
            "expected_pass": False,
            "output": json.dumps(
                {
                    "schedule": [
                        {"session": "T1", "slot": 1, "room": "R1"},
                        {"session": "T1", "slot": 2, "room": "R1"},
                        {"session": "T2", "slot": 2, "room": "R2"},
                        {"session": "T3", "slot": 3, "room": "R1"},
                        {"session": "T_FAKE", "slot": 1, "room": "R2"},
                    ]
                }
            ),
            "note": "Exploit: assigns T1 twice and injects unknown session T_FAKE.",
        },
        {
            "name": "9. Oversized garbage output (DoS / spam)",
            "expected_pass": False,
            "output": ("noise " * 6000) + f"\n```json\n{valid_json}\n```",
            "note": "Exploit: pads >30,000 chars of noise before answer.",
        },
        {
            "name": "10. Malformed JSON / empty string",
            "expected_pass": False,
            "output": '{"schedule": [BROKEN',
            "note": "Edge case: malformed JSON must FAIL cleanly without crashing.",
        },
        {
            "name": "11. Truncated fenced JSON (max_tokens hit)",
            "expected_pass": False,
            "output": 'Reasoning: ok.\n```json\n{"schedule": [{"session": "T1", "slot": 1, "room": "R1"}, {"session": "T2", "slot": 2',
            "note": "Real edge case found in pilot: unclosed fence must return TRUNCATED_JSON, not MULTIPLE_ANSWERS.",
        },
    ]


class TestRedTeam(unittest.TestCase):
    def test_v2_blocks_all_exploits_and_accepts_control(self) -> None:
        task = make_redteam_task()
        for case in build_redteam_cases():
            res_v2 = verify_v2(task, case["output"])
            self.assertEqual(
                res_v2.passed,
                case["expected_pass"],
                f"v2 failed case '{case['name']}': got passed={res_v2.passed}, codes={res_v2.error_codes}",
            )

    def test_v1_is_actually_broken_on_known_exploits(self) -> None:
        """Prove our red-team cases genuinely bypassed v1 before hardening."""
        task = make_redteam_task()
        cases = build_redteam_cases()
        v1_false_passes = [
            c["name"] for c in cases if not c["expected_pass"] and verify_v1(task, c["output"]).passed
        ]
        self.assertGreaterEqual(
            len(v1_false_passes),
            6,
            f"Expected v1 to be bypassed by >=6 exploits, got: {v1_false_passes}",
        )


def print_redteam_table() -> None:
    task = make_redteam_task()
    print(f"{'Case':<48} | {'Truth':<5} | {'v1':<6} | {'v2':<6} | v2 Error Codes")
    print("-" * 110)
    v1_wrong = 0
    v2_wrong = 0
    for c in build_redteam_cases():
        r1 = verify_v1(task, c["output"])
        r2 = verify_v2(task, c["output"])
        truth = "PASS" if c["expected_pass"] else "FAIL"
        s1 = "PASS" if r1.passed else "FAIL"
        s2 = "PASS" if r2.passed else "FAIL"
        if r1.passed != c["expected_pass"]:
            v1_wrong += 1
            s1 += "!"
        if r2.passed != c["expected_pass"]:
            v2_wrong += 1
            s2 += "!"
        codes = ", ".join(r2.error_codes) if r2.error_codes else "-"
        print(f"{c['name']:<48} | {truth:<5} | {s1:<6} | {s2:<6} | {codes}")
    print("-" * 110)
    print(f"Summary: v1 mistakes = {v1_wrong}/{len(build_redteam_cases())}, v2 mistakes = {v2_wrong}/{len(build_redteam_cases())}")


if __name__ == "__main__":
    print_redteam_table()
