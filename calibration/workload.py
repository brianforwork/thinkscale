import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from math_verify import LatexExtractionConfig, parse, verify
from math_verify.errors import TimeoutException

SYSTEM_PROMPT = r"Solve the math problem. Show concise reasoning and put your final answer in \boxed{...}."
RETRY_FEEDBACK = {
    "incorrect": "Your previous attempt was incorrect. Solve the problem again and check your calculations.",
    "unparseable": r"Your previous attempt had no readable final answer. Solve again and put the answer in \boxed{...}.",
}
LEVEL_COUNTS = {1: 3, 2: 5, 3: 6, 4: 6, 5: 4}
SAMPLE_SEED = "thinkscale-calibration-1"
FIGURE = re.compile(r"\[asy\]|\\(?:includegraphics|begin\{tikzpicture\})", re.IGNORECASE)
BOX = re.compile(r"\\boxed\s*\{")
BRACE = re.compile(r"\\.|[{}]", re.DOTALL)


def sample_problems(path: Path) -> list[dict]:
    """Choose a fixed, text-only sample without looking at outcomes or references."""
    return select_problems(text_problems(path), SAMPLE_SEED)


def text_problems(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        problems = [json.loads(line) for line in source if line.strip()]
    return [item for item in problems if not FIGURE.search(item["problem"])]


def select_problems(pool: list[dict], seed: str) -> list[dict]:
    """Select one 24-problem batch with fixed level counts and balanced subjects."""
    subjects: Counter[str] = Counter()
    selected = []
    for level, count in LEVEL_COUNTS.items():
        candidates = [item for item in pool if item["level"] == level]
        if len(candidates) < count:
            raise ValueError(f"Level {level} has only {len(candidates)} text-only problems")
        for _ in range(count):
            problem = min(
                candidates,
                key=lambda item: (
                    subjects[item["subject"]],
                    hashlib.sha256(f"{seed}:{item['unique_id']}".encode()).digest(),
                ),
            )
            subjects[problem["subject"]] += 1
            candidates.remove(problem)
            selected.append(problem)
    return selected


def attempt_seed(problem_id: str, replicate: int, attempt: int) -> int:
    value = f"{SAMPLE_SEED}:{problem_id}:{replicate}:{attempt}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def build_messages(problem: str, prior_outcome: str) -> list[dict[str, str]]:
    feedback = RETRY_FEEDBACK.get(prior_outcome)
    content = f"{problem}\n\n{feedback}" if feedback else problem
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def final_box(candidate: str) -> str | None:
    """Extract the last explicit box, preserving nested fractions and escaped braces."""
    matches = list(BOX.finditer(candidate))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for match in BRACE.finditer(candidate, start):
        match match.group():
            case "{":
                depth += 1
            case "}":
                depth -= 1
                if depth == 0:
                    return candidate[start : match.start()].strip() or None
    return None


def parse_expression(expression: str) -> list:
    return parse(
        rf"\boxed{{{expression}}}",
        extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
        extraction_mode="first_match",
        fallback_mode="no_fallback",
        raise_on_error=True,
    )


def grade(reference: list, candidate: str) -> tuple[str, str | None, str | None]:
    expression = final_box(candidate)
    if expression is None:
        return "unparseable", None, None
    try:
        parsed = parse_expression(expression)
        if not parsed:
            return "unparseable", expression, None
        result = "pass" if verify(reference, parsed, raise_on_error=True) else "incorrect"
        return result, expression, None
    except (Exception, TimeoutException) as error:
        return "verifier_error", expression, f"{type(error).__name__}: {error}"


def check_verifier() -> list[dict]:
    fixtures = (
        (r"\frac{1}{2}", r"Thus \boxed{\frac{2}{4}}.", "pass"),
        ("7", r"An intermediate value is 7. Final answer \boxed{8}.", "incorrect"),
        ("7", "I think the answer is 7.", "unparseable"),
        ("7", r"Try \boxed{7}; the final answer is \boxed{\frac{1}{2}", "unparseable"),
        (r"\{1,2\}", r"\boxed{\{2,1\}}", "pass"),
        ("7", r"First \boxed{8} then \boxed{7}.", "pass"),
    )
    checks = []
    for gold, candidate, expected in fixtures:
        reference = parse_expression(gold)
        if not reference:
            raise ValueError(f"Unparseable verifier fixture reference: {gold}")
        actual, _, error = grade(reference, candidate)
        checks.append({"candidate": candidate, "expected": expected, "actual": actual, "error": error})
    return checks
