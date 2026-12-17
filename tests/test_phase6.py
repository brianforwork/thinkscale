import math
import unittest

from phase2.replay import Attempt, ReadyAttempt, replay
from phase6.model import Features, Observation, fit, predict, rank_ready
from phase6.train import Batch, check_partitions


PLAN = {
    "sampling": {"generation_limit": 8},
    "max_attempts": 4,
    "model": {"repo": "test", "revision": "model"},
    "cost_priors": {"by_attempt": {}, "pooled": {"observations": 1, "generated_tokens": 2}},
}


def artifact():
    features = [
        Observation(Features(1, 3, "no_prior_attempt"), False, 8),
        Observation(Features(1, 1, "no_prior_attempt"), True, 3),
        Observation(Features(2, 4, "incorrect"), True, 4),
        Observation(Features(3, 4, "unparseable"), False, 8),
    ]
    return fit(features, PLAN)


class Phase6Tests(unittest.TestCase):
    def test_features_use_only_completed_history_and_frozen_prompt(self):
        track = [
            Attempt(3, 11, 7, "incorrect", 1, 4, 2),
            Attempt(4, 12, 8, "verifier_error", 1, 4, 2),
        ]
        first, second = Batch("a", "hash", {"problem": track}).observations()
        self.assertEqual(first.features, Features(1, 3, "no_prior_attempt"))
        self.assertEqual(second.features, Features(2, 4, "incorrect"))
        self.assertIsNone(second.passed)
        self.assertEqual(second.generated_tokens, 4)
        self.assertEqual(second.features.vector(8, 4), (1 / 3, 0.5, 1.0, 0.0))

    def test_learned_probability_and_cost_can_be_enabled_independently(self):
        model = artifact()
        model["success"] = {"intercept": -5, "weights": [0, 12, 0, 0]}
        model["cost"] = {"intercept": 2, "weights": [0, 0, 0, 0]}
        features = Features(1, 3, "no_prior_attempt")
        baseline = predict(model, features, "heuristic")
        success = predict(model, features, "learned_success")
        cost = predict(model, features, "learned_cost")
        both = predict(model, features, "learned")
        self.assertEqual(success.generated_tokens, baseline.generated_tokens)
        self.assertEqual(cost.pass_probability, baseline.pass_probability)
        self.assertAlmostEqual(both.pass_probability, 1 / (1 + math.exp(0.5)))
        self.assertEqual(both.generated_tokens, 2)
        self.assertEqual(predict(model, Features(2, 3, "inference_lost"), "learned"),
                         predict(model, Features(2, 3, "inference_lost"), "attempt_aware"))

    def test_replay_admits_first_affordable_job_even_when_model_scores_it_lower(self):
        model = artifact()
        model["success"] = {"intercept": -5, "weights": [0, 12, 0, 0]}
        model["cost"] = {"intercept": 2, "weights": [0, 0, 0, 0]}
        tracks = {
            "unaffordable": [Attempt(7, 15, 8, "pass", 0, 1, 0)],
            "second-choice": [Attempt(1, 9, 2, "pass", 0, 1, 0)],
            "first-choice": [Attempt(3, 11, 4, "pass", 0, 1, 0)],
        }
        self.assertEqual(rank_ready(model, "learned", [
            ReadyAttempt("first-choice", 1, 3, 11, 0, 2),
            ReadyAttempt("unaffordable", 1, 7, 15, 0, 0),
        ])[0].problem_id, "unaffordable")
        result, events = replay(tracks, 14, "learned", PLAN["cost_priors"],
                                rank=lambda ready: rank_ready(model, "learned", ready))
        dispatches = [event for event in events if event["event"] == "dispatched"]
        self.assertEqual([(event["problem_id"], event["attempt_bound"]) for event in dispatches],
                         [("first-choice", 11), ("second-choice", 9)])
        self.assertEqual(result["verified_solves"], 2)
        self.assertTrue(all(e["charged_tokens"] + e["reserved_tokens"] <= 14 for e in events))

    def test_partitions_reject_problem_leakage_across_batches(self):
        frozen = {"batches": [{"split": "heldout", "problem_ids": ["secret"]}], "calibration_problem_ids": ["cal"]}
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_partitions([Batch("a", "hash", {"secret": []})], frozen)
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_partitions([Batch("a", "hash", {"same": []}), Batch("b", "hash", {"same": []})], frozen)
