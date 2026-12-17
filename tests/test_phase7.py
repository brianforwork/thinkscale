import unittest

from phase7.decision import evaluate
from phase7.live import metrics
from phase7.study import ADAPTIVE, BASELINES, POLICIES, manifest_sha, paired_difference


class Phase7Tests(unittest.TestCase):
    def test_pairing_preserves_mixed_batch_directions(self):
        summary = paired_difference([-1, 0, 1, 0])
        self.assertEqual(summary["total_difference"], 0)
        self.assertEqual(summary["bootstrap_95_percent_total"], [-3, 3])
        self.assertEqual((summary["winning_batches"], summary["tied_batches"], summary["losing_batches"]), (1, 2, 1))

    def test_release_rule_requires_both_baselines(self):
        manifest = {"token_caps": [10, 20, 30], "primary_cap": 20, "live": {"problem_ids": ["a"], "token_cap": 10},
                    "promotion_rule": "Repeated improvement against the two baselines"}
        digest = manifest_sha(manifest)
        cap = {
            "paired_solves": {
                policy: {baseline: paired_difference([1, 1, 1, 1] if baseline == "round_robin" else [0] * 4)
                         for baseline in BASELINES}
                for policy in ADAPTIVE
            },
            "policies": {"learned": {"verified_solves": 12}, "heuristic": {"verified_solves": 11}},
        }
        replay = {"comparison_manifest_sha256": digest, "token_caps": {str(key): cap for key in manifest["token_caps"]}}
        live = {
            "comparison_manifest_sha256": digest, "problem_ids": ["a"],
            "runs": [{"policy": p, "token_cap": 10, "verified_solves": 1, "charged_tokens": 5,
                      "attempted_problems": 1, "wall_seconds": 2} for p in POLICIES],
        }
        self.assertEqual(evaluate(manifest, replay, live)["recommended_default"], "round_robin")
        cap["paired_solves"]["learned"]["cheapest_first"] = paired_difference([1] * 4)
        self.assertEqual(evaluate(manifest, replay, live)["recommended_default"], "learned")

    def test_live_audit_fields_require_a_bounded_and_unique_grant(self):
        state = {
            "id": "example", "state": "complete", "policy": "round_robin", "token_cap": 10,
            "reserved_tokens": 0, "conservative_tokens": 0, "confirmed_tokens": 5, "available_tokens": 5,
            "attempts": [{"id": "a-1", "task_id": "a", "token_bound": 8, "usage_tokens": 5, "outcome": "pass"}],
            "tasks": [{"id": "a", "outcome": "pass"}],
            "events": [
                {"kind": kind, "attempt_id": attempt_id, "tokens": tokens, "created_at": "2026-12-15T00:00:00Z"}
                for kind, attempt_id, tokens in (
                    ("batch_created", None, 10), ("attempt_reserved", "a-1", 8), ("dispatch_granted", "a-1", 8),
                    ("attempt_confirmed", "a-1", 5), ("attempt_verified", "a-1", 0), ("admission_blocked", None, 6),
                )
            ],
        }
        result = metrics(state, 1)
        self.assertEqual(result["peak_exposure"], 8)
        self.assertEqual(result["attempted_problems"], 1)
        self.assertEqual(result["highest_ranked_attempt_blocked"], 1)
        state["events"].insert(3, state["events"][2])
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            metrics(state, 1)
