"""Local benchmark output and comparison paths shared by the command-line tools."""

import argparse
import json
from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def result_path(value: str) -> Path:
    """Resolve bare names under results, preserving explicit paths such as ./run.json."""
    path = Path(value)
    return RESULTS_DIR / path if value == path.name else path


def new_result(value: str) -> Path:
    path = result_path(value)
    if path.exists():
        raise argparse.ArgumentTypeError(f"{path} already exists. Choose a new output name.")
    return path


def add_json_argument(parser):
    parser.add_argument("--json", type=new_result, help="Save a new JSON file (default directory: benchmarks/results/)")


def write_result(path: Path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(f"Saved {path}")
