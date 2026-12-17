import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

MODEL = "mlx-community/Qwen2.5-Math-1.5B-Instruct-4bit"
MODEL_REVISION = "ab004e134e47042c3db99d1721371626b520ac73"
MODEL_FILES = ("*.json", "*.safetensors", "merges.txt")
DATASET = "HuggingFaceH4/MATH-500"
DATASET_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
CACHE = Path(os.environ.get("THINKSCALE_ASSET_CACHE") or Path(__file__).resolve().parents[1] / ".calibration-cache")


def assets(*, local_only: bool = True) -> tuple[Path, Path]:
    dataset = hf_hub_download(
        DATASET,
        "test.jsonl",
        repo_type="dataset",
        revision=DATASET_REVISION,
        cache_dir=CACHE,
        local_files_only=local_only,
        token=False,
    )
    model = snapshot_download(
        MODEL,
        revision=MODEL_REVISION,
        allow_patterns=MODEL_FILES,
        cache_dir=CACHE,
        local_files_only=local_only,
        token=False,
    )
    return Path(model), Path(dataset)


if __name__ == "__main__":
    for path in assets(local_only=False):
        print(path)
