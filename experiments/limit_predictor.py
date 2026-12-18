"""Fit a pre-dispatch 512/768 predictor and evaluate it on a fresh MLX batch."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from calibration.assets import assets
from calibration.run import write_json
from calibration.workload import text_problems
from experiments.adaptive_limits import LONG_LIMIT, SHORT_LIMIT, freeze_batch, run_comparison
from experiments.limit_training_data import read_rows

EVAL_SAMPLE = "thinkscale-learned-limits-eval-1"
TARGET_RECALL = 0.90
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def prompt_features(problem: dict, input_tokens: int, *, level_only: bool = False) -> dict[str, float]:
    features = {f"level={problem['level']}": 1.0}
    if level_only:
        return features
    prompt = problem["problem"]
    features.update({
        f"subject={problem['subject']}": 1.0,
        "log_input_tokens": math.log1p(input_tokens),
        "log_number_count": math.log1p(len(NUMBER.findall(prompt))),
        "log_equality_count": math.log1p(prompt.count("=")),
        "log_fraction_count": math.log1p(prompt.count(r"\frac")),
        "log_exponent_count": math.log1p(prompt.count("^")),
        "log_latex_command_count": math.log1p(len(re.findall(r"\\[a-zA-Z]+", prompt))),
    })
    return features


def recall_cutoff(scores, needs_long, target: float) -> float:
    positives = sorted((float(score) for score, needed in zip(scores, needs_long, strict=True) if needed), reverse=True)
    if not positives or not 0 < target <= 1:
        raise ValueError("Recall threshold requires positive examples and a target between zero and one")
    return positives[math.ceil(target * len(positives)) - 1]


def fit_variant(features, needs_long, batches):
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = make_pipeline(DictVectorizer(sparse=False), StandardScaler(), LogisticRegression(alpha=4, max_iter=1000))
    labels = np.asarray(needs_long)
    scores = cross_val_predict(pipeline, features, labels, groups=batches, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
    threshold = recall_cutoff(scores, labels, TARGET_RECALL)
    chose_long = scores >= threshold
    missed = int(np.sum(labels & ~chose_long))
    metrics = {
        "brier": float(brier_score_loss(labels, scores)), "roc_auc": float(roc_auc_score(labels, scores)),
        "out_of_fold_recall": 1 - missed / int(labels.sum()), "out_of_fold_missed_long": missed,
        "out_of_fold_preferred_512": int(np.sum(~chose_long)), "threshold": threshold,
    }
    vectorizer, scaler, model = pipeline.fit(features, labels).steps
    weights = model[1].coef_[0] / scaler[1].scale_
    weights_by_feature = dict(zip(vectorizer[1].get_feature_names_out().tolist(), weights.tolist(), strict=True))
    model_data = {"weights": weights_by_feature, "intercept": float(model[1].intercept_[0] - weights @ scaler[1].mean_),
                  "threshold": threshold}
    return model_data, metrics


def propose_limit(model: dict, problem: dict, input_tokens: int) -> tuple[int, float]:
    features = prompt_features(problem, input_tokens)
    logit = model["intercept"] + sum(value * model["weights"].get(name, 0.0) for name, value in features.items())
    probability = 1 / (1 + math.exp(-max(-50, min(50, logit))))
    return (LONG_LIMIT if probability >= model["threshold"] else SHORT_LIMIT), probability


def train(labels_path: Path, output: Path, dataset_path: Path) -> None:
    labels = read_rows(labels_path)
    dataset = {problem["unique_id"]: problem for problem in text_problems(dataset_path)}
    ids = [row["problem_id"] for row in labels]
    batches = [row["batch"] for row in labels]
    needs_long = [row["needed_768"] for row in labels]
    if len(set(ids)) != len(ids) or len(set(batches)) < 3 or set(needs_long) != {False, True}:
        raise ValueError("Training requires unique problems from at least three batches and both outcomes")

    def vectors(level_only: bool):
        return [prompt_features(dataset[row["problem_id"]], row["input_tokens"], level_only=level_only) for row in labels]

    _, level_metrics = fit_variant(vectors(True), needs_long, batches)
    model, feature_metrics = fit_variant(vectors(False), needs_long, batches)
    previous_short = [dataset[problem_id]["level"] < 4 for problem_id in ids]
    previous_missed = sum(short and needed for short, needed in zip(previous_short, needs_long, strict=True))
    previous_rule = {"recall": 1 - previous_missed / sum(needs_long), "missed_long": previous_missed,
                     "preferred_512": sum(previous_short)}
    artifact = {
        "schema_version": 1, "training_problem_ids": ids, "training_batches": sorted(set(batches)),
        "positive_labels": sum(needs_long), "target_recall": TARGET_RECALL,
        "training_labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "validation": {"method": "leave-one-batch-out", "previous_difficulty_rule": previous_rule,
                       "difficulty_only": level_metrics, "prompt_features": feature_metrics},
        "model": model,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(artifact, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"labels": len(ids), "positive_labels": sum(needs_long), **artifact["validation"]}, indent=2), flush=True)


def evaluate(args, model_path: Path, dataset_path: Path) -> None:
    raw = args.predictor.read_bytes()
    predictor = json.loads(raw)
    previous = json.loads(args.previous_manifest.read_bytes())
    if predictor["schema_version"] != 1:
        raise ValueError("Unexpected limit predictor schema")
    excluded = set(previous["problem_ids"]) | set(predictor["training_problem_ids"])
    cohort, manifest = freeze_batch(dataset_path, args.frozen_plan, args.expansion_plan,
                                    sample=EVAL_SAMPLE, prior_problem_ids=excluded)
    if excluded & set(manifest["problem_ids"]) or previous["batch_token_cap"] != manifest["batch_token_cap"]:
        raise ValueError("The evaluation must use fresh problems and the previous shared token cap")
    manifest["limit_predictor_sha256"] = hashlib.sha256(raw).hexdigest()
    manifest["policies"]["adaptive_512_768"] = "learned probability threshold with a 512 fallback"

    def propose(problem: dict, input_tokens: int) -> tuple[int, float]:
        return propose_limit(predictor["model"], problem, input_tokens)

    run_comparison(model_path, cohort, manifest, args.output, propose=propose)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    fit = subcommands.add_parser("train")
    fit.add_argument("--labels", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    run = subcommands.add_parser("evaluate")
    run.add_argument("--predictor", type=Path, required=True)
    run.add_argument("--previous-manifest", type=Path, required=True)
    run.add_argument("--frozen-plan", type=Path, required=True)
    run.add_argument("--expansion-plan", type=Path, action="append", required=True)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_path, dataset_path = assets()
    if args.command == "train":
        train(args.labels, args.output, dataset_path)
    else:
        evaluate(args, model_path, dataset_path)


if __name__ == "__main__":
    main()
