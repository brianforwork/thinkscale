import argparse
import json
from pathlib import Path

from phase7.study import replay_study, sha

REFERENCE = Path(__file__).resolve().parent / "heldout"


def verify_replay(output: Path) -> dict:
    reference = REFERENCE
    manifest = json.loads((reference / "manifest.json").read_bytes())
    expected = json.loads((reference / "expected.json").read_bytes())
    result = replay_study(manifest, reference / "plan.json", reference / "scheduler.json",
                          reference / "collection", output)
    for name, digest in expected["sha256"].items():
        if sha((output / name).read_bytes()) != digest:
            raise RuntimeError(f"Frozen benchmark differs in {name}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the released held-out benchmark from bundled traces.")
    parser.add_argument("--output", type=Path, required=True)
    result = verify_replay(parser.parse_args().output)
    print(f"Matched the reference output for all {len(result['runs'])} held-out runs")


if __name__ == "__main__":
    main()
