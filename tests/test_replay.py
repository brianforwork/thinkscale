import json
import tempfile
import unittest
from pathlib import Path

from calibration.run import read_checkpoint
from phase2.replay import Attempt, hindsight_upper_bound, load_batch, replay


PRIORS = {
    "by_attempt": {"1": {"generated_tokens": 10, "observations": 2}},
    "pooled": {"generated_tokens": 10, "observations": 2},
}


def successful(input_tokens, output_tokens, limit):
    return Attempt(input_tokens, input_tokens + limit, input_tokens + output_tokens, "pass", 0, 10, 4)


def receipt(problem_id, attempt, outcome, prior_outcome="no_prior_attempt"):
    return {
        "problem_id": problem_id,
        "attempt": attempt,
        "replicate": 0,
        "prior_outcome": prior_outcome,
        "outcome": outcome,
        "accounting_ok": True,
        "prepared_input_tokens": 2,
        "input_tokens": 2,
        "generated_tokens": 3,
        "generation_limit": 5,
        "charged_tokens": 5,
        "reserved_tokens": 7,
        "prepare_seconds": 0.001,
        "inference_seconds": 0.002,
        "verify_seconds": 0.003,
    }


def jsonl(*rows):
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


class ReplayTests(unittest.TestCase):
    def test_policies_take_different_first_attempts_under_the_same_cap(self):
        tracks = {"long": [successful(5, 2, 5)], "short": [successful(1, 1, 5)]}
        round_robin = replay(tracks, 10, "round_robin", PRIORS)
        cheapest = replay(tracks, 10, "cheapest_first", PRIORS)
        self.assertEqual(round_robin[1][0]["problem_id"], "long")
        self.assertEqual(cheapest[1][0]["problem_id"], "short")
        self.assertEqual(round_robin[0]["token_cap"], cheapest[0]["token_cap"])
        self.assertEqual(round_robin, replay(tracks, 10, "round_robin", PRIORS))
        self.assertEqual(cheapest, replay(tracks, 10, "cheapest_first", PRIORS))
        self.assertEqual(hindsight_upper_bound(tracks, 10), 2)

    def test_ledger_uses_bound_and_releases_unused_capacity_at_settlement(self):
        tracks = {
            "too_large": [successful(8, 1, 5)],
            "a": [successful(2, 1, 5)],
            "b": [successful(2, 1, 5)],
        }
        metrics, events = replay(tracks, 10, "round_robin", PRIORS)
        self.assertEqual(metrics["verified_solves"], 2)
        self.assertEqual(metrics["charged_tokens"], 6)
        self.assertEqual(metrics["peak_exposure"], 10)
        self.assertEqual([e["problem_id"] for e in events if e["event"] == "dispatched"], ["a", "b"])
        self.assertTrue(all(e["charged_tokens"] + e["reserved_tokens"] <= 10 for e in events))

    def test_settlement_and_verification_are_observed_at_distinct_times(self):
        failure = Attempt(1, 6, 3, "incorrect", 0, 10, 50)
        tracks = {
            "a": [failure, successful(1, 1, 5)],
            "b": [successful(1, 1, 5)],
        }
        metrics, events = replay(tracks, 20, "round_robin", PRIORS)
        dispatches = [(e["problem_id"], e["attempt"], e["at_us"]) for e in events if e["event"] == "dispatched"]
        self.assertEqual(dispatches, [("a", 1, 0), ("b", 1, 10), ("a", 2, 60)])
        self.assertEqual(metrics["verified_solves"], 2)

    def test_loader_requires_complete_trace_and_rejects_an_attempt_after_success(self):
        first = receipt("a", 1, "incorrect")
        second = receipt("a", 2, "pass", "incorrect")
        tracks = load_batch(jsonl(first, second), ["a"], 4, 5)
        self.assertEqual([attempt.outcome for attempt in tracks["a"]], ["incorrect", "pass"])
        with self.assertRaisesRegex(ValueError, "Missing attempts"):
            load_batch(jsonl(first), ["a"], 4, 5)
        with self.assertRaisesRegex(ValueError, "Unexpected attempt"):
            load_batch(jsonl(first, second, receipt("a", 3, "pass", "pass")), ["a"], 4, 5)
        with self.assertRaisesRegex(ValueError, "Invalid token receipt"):
            load_batch(jsonl({**second, "attempt": 1, "prior_outcome": "no_prior_attempt",
                              "generated_tokens": 6, "charged_tokens": 8}), ["a"], 4, 5)

    def test_checkpoint_preserves_committed_rows_and_drops_a_partial_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attempts.jsonl"
            first = receipt("a", 1, "incorrect")
            path.write_bytes(jsonl(first) + b'{"problem_id":"a"')
            rows = read_checkpoint(path, [{"unique_id": "a"}], 4, 5)
            self.assertEqual(rows, [first])
            self.assertEqual(path.read_bytes(), jsonl(first))


if __name__ == "__main__":
    unittest.main()
