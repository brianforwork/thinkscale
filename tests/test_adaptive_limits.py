import io
import json
import tempfile
import unittest
from pathlib import Path

from experiments.adaptive_limits import compare, dispatch
from experiments.limit_predictor import propose_limit, recall_cutoff


class FixtureBackend:
    def tokenize(self, messages):
        return [1] * 80

    def generate(self, tokens, limit, seed):
        return {"candidate": r"\boxed{4}", "input_tokens": len(tokens), "generated_tokens": 400,
                "charged_tokens": len(tokens) + 400, "reserved_tokens": len(tokens) + limit,
                "finish_reason": "stop"}


class AdaptiveLimitTests(unittest.TestCase):
    def test_predictor_gets_only_pre_dispatch_features(self):
        problem = {"unique_id": "moderate", "level": 3, "subject": "Algebra", "problem": "2+2", "answer": "4"}
        model = {"threshold": 0.5, "intercept": -1.0, "weights": {"subject=Algebra": 2.0}}
        seen = []

        def propose(prepared, input_tokens):
            seen.append(set(prepared))
            return propose_limit(model, prepared, input_tokens)

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = compare(FixtureBackend(), [problem], 900, output, propose=propose)
            reserve = json.loads((output / "adaptive_512_768.jsonl").read_text().splitlines()[0])
        self.assertEqual(seen, [{"level", "subject", "problem"}])
        self.assertEqual(result["policies"]["adaptive_512_768"]["dispatched_by_generation_limit"], {768: 1})
        self.assertGreater(reserve["predicted_need_768"], 0.5)

    def test_recall_cutoff_uses_scores_of_long_only_solves(self):
        self.assertEqual(recall_cutoff([0.9, 0.75, 0.7, 0.4], [False, True, True, True], 2 / 3), 0.7)

    def test_shared_cap_controls_admission_in_each_arm(self):
        cohort = [{"unique_id": name, "level": level, "problem": "2+2", "answer": "4"}
                  for name, level in (("first", 1), ("hard", 5), ("last", 2))]
        with tempfile.TemporaryDirectory() as tmp:
            result = compare(FixtureBackend(), cohort, 1230, Path(tmp))
            events = [json.loads(line) for line in (Path(tmp) / "adaptive_512_768.jsonl").read_text().splitlines()]

        fixed, adaptive = (result["policies"][key] for key in ("fixed_768", "adaptive_512_768"))
        self.assertEqual((fixed["verified_solves"], fixed["charged_tokens"]), (1, 480))
        self.assertEqual((adaptive["verified_solves"], adaptive["charged_tokens"]), (2, 960))
        self.assertEqual(adaptive["long_limit_fallbacks"], 1)
        self.assertEqual(result["adaptive_only"], ["hard"])
        self.assertEqual([event["event"] for event in events], ["reserved", "settled", "reserved", "settled", "blocked"])
        self.assertEqual(events[2]["available_after"], 158)

    def test_receipt_exceeding_the_grant_is_not_settled(self):
        class OverrunBackend(FixtureBackend):
            def generate(self, tokens, limit, seed):
                return {**super().generate(tokens, limit, seed), "generated_tokens": limit + 1}

        stream = io.StringIO()
        with self.assertRaisesRegex(RuntimeError, "Invalid MLX usage receipt"):
            dispatch(OverrunBackend(), "fixed_768", {"unique_id": "overrun", "level": 3}, [1] * 80, [], 1000, stream)
        self.assertEqual([json.loads(line)["event"] for line in stream.getvalue().splitlines()], ["reserved"])
