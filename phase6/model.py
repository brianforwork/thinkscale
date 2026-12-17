import math
from dataclasses import dataclass

from phase2.replay import ReadyAttempt

FEATURES = ("attempt_fraction", "prompt_to_generation_limit", "previous_incorrect", "previous_unparseable")
OUTCOMES = ("no_prior_attempt", "incorrect", "unparseable")
ADAPTIVE_POLICIES = ("attempt_aware", "heuristic", "learned_success", "learned_cost", "learned")


@dataclass(frozen=True)
class Features:
    number: int
    input_tokens: int
    previous_outcome: str

    def vector(self, limit: int, max_attempts: int) -> tuple[float, ...]:
        return (
            (self.number - 1) / max(1, max_attempts - 1),
            self.input_tokens / limit,
            float(self.previous_outcome == "incorrect"),
            float(self.previous_outcome == "unparseable"),
        )


@dataclass(frozen=True)
class Observation:
    features: Features
    passed: bool | None
    generated_tokens: int


@dataclass(frozen=True)
class Estimate:
    pass_probability: float
    generated_tokens: float


def fit(observations: list[Observation], plan: dict) -> dict:
    from sklearn.linear_model import LogisticRegression, Ridge

    if {row.passed for row in observations if row.passed is not None} != {True, False}:
        raise ValueError("Fitting requires both passing and failing verifier outcomes")
    limit = plan["sampling"]["generation_limit"]
    max_attempts = plan["max_attempts"]
    prior = table(observations, max_attempts)
    features = [row.features.vector(limit, max_attempts) for row in observations]
    graded = [(vec, row.passed) for vec, row in zip(features, observations) if row.passed is not None]
    x_success, y_success = zip(*graded)
    logistic = LogisticRegression(alpha=1, max_iter=1000).fit(x_success, y_success)
    ridge = Ridge(alpha=4).fit(features, [row.generated_tokens for row in observations])
    return {
        "schema_version": 1,
        "workload": "math",
        "model": f"{plan['model']['repo']}@{plan['model']['revision']}",
        "generation_limit": limit,
        "max_attempts": max_attempts,
        "features": list(FEATURES),
        "prior": prior,
        "cheapest_first": plan["cost_priors"],
        "success": {"intercept": float(logistic.intercept_[0]), "weights": logistic.coef_[0].tolist()},
        "cost": {"intercept": float(ridge.intercept_), "weights": ridge.coef_.tolist()},
    }


def table(rows: list[Observation], max_attempts: int) -> dict:
    def smooth(samples: list[Observation], parent: Estimate, strength: int) -> Estimate:
        graded = [row.passed for row in samples if row.passed is not None]
        return Estimate(
            (sum(graded) + strength * parent.pass_probability) / (len(graded) + strength),
            (sum(row.generated_tokens for row in samples) + strength * parent.generated_tokens)
            / (len(samples) + strength),
        )

    pooled = Estimate(
        (sum(row.passed is True for row in rows) + 1) / (sum(row.passed is not None for row in rows) + 2),
        sum(row.generated_tokens for row in rows) / len(rows),
    )
    priors = {"pooled": vars(pooled)}
    for n in range(1, max_attempts + 1):
        attempts = [row for row in rows if row.features.number == n]
        by_attempt = smooth(attempts, pooled, 5)
        priors[str(n)] = vars(by_attempt)
        for outcome in OUTCOMES:
            group = [row for row in attempts if row.features.previous_outcome == outcome]
            priors[f"{n}:{outcome}"] = vars(smooth(group, by_attempt, 5))
    return priors


def predict(bundle: dict, features: Features, policy: str) -> Estimate:
    prior = bundle["prior"]
    attempt = prior.get(str(features.number), prior["pooled"])
    subgroup = prior.get(f"{features.number}:{features.previous_outcome}", attempt)
    if policy == "attempt_aware":
        return Estimate(**attempt)
    probability = subgroup["pass_probability"]
    generated = subgroup["generated_tokens"]
    if features.previous_outcome in OUTCOMES:
        vector = features.vector(bundle["generation_limit"], bundle["max_attempts"])

        def linear(model: dict) -> float:
            return model["intercept"] + sum(value * weight for value, weight in zip(vector, model["weights"]))

        if policy in {"learned_success", "learned"}:
            logit = linear(bundle["success"])
            probability = 1 / (1 + math.exp(-max(-50, min(50, logit))))
        if policy in {"learned_cost", "learned"}:
            generated = max(1, min(bundle["generation_limit"], linear(bundle["cost"])))
    return Estimate(probability, generated)


def rank_ready(bundle: dict, policy: str, ready: list[ReadyAttempt]) -> list[ReadyAttempt]:
    def key(attempt: ReadyAttempt) -> tuple[float, int, str]:
        features = Features(attempt.number, attempt.input_tokens, attempt.previous_outcome)
        prediction = predict(bundle, features, policy)
        score = prediction.pass_probability / (features.input_tokens + prediction.generated_tokens)
        return -score, attempt.ready_at, attempt.problem_id

    return sorted(ready, key=key)
