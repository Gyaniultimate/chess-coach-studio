"""Reproducible v2 evaluation & comparison harness (raw model vs base vs v1).

Runs:
  1. Unseen tactical dev21 (board-evidence-1 JSON screening) via src.eval_ollama
  2. Frozen strategic_dev_100 (5 plain-English modes) via src.strategic_eval_any
  3. Prints comparison table against saved Base (qwen3.5:9b) and v1 (chess-coach-qwen35:v1) baselines
     alongside acceptance criteria.

Usage after deploying chess-coach-qwen35:v2 in local Ollama:
    .\\venv\\Scripts\\python.exe -B -m src.eval_v2_suite --model chess-coach-qwen35:v2 --tag v2
"""

import argparse
import json
from pathlib import Path

from .eval_ollama import eval_dev21
from .splits import OUT
from .strategic_eval_any import run_eval as run_strategic_eval

ACCEPTANCE = {
    "tactical_dev21_min_pass": 15,      # >= 15/21 (71.4%, no regression vs v1)
    "tactical_dev21_schema": 21,        # 21/21 valid JSON
    "strategic_dev100_min_pass": 65,    # >= 65/100 (vs Base 26/100, v1 13/100)
    "strategic_per_mode_min": 12,       # >= 12/20 in every single mode
    "strategic_max_critical": 15,       # <= 15/100 critical errors (vs Base 60, v1 72)
    "median_latency_max_s": 4.5,        # <= 4.5s on RTX 4070 Laptop Ollama
}


def load_json(p: Path) -> dict | None:
    return json.loads(p.read_bytes()) if p.exists() else None


def print_comparison(tag: str) -> None:
    print("\n=== TACTICAL DEV21 COMPARISON (Raw Model, board-evidence-1) ===")
    for label, p in (
        ("Base qwen3.5:9b", OUT / "dev_eval/dev21_base/summary.json"),
        ("v1 chess-coach", OUT / "dev_eval/dev21_v1/summary.json"),
        (f"{tag} candidate", OUT / f"dev_eval/dev21_{tag}/summary.json"),
    ):
        d = load_json(p)
        if d:
            print(f"  {label:18s}: {d['passed']:2d}/{d['count']} ({100*d['pass_rate']:5.1f}%) | schema {d['schema_pass']}/{d['count']} | median {d['median_seconds']}s")

    print("\n=== STRATEGIC DEV100 COMPARISON (Raw Model, 5 Plain-English Modes) ===")
    for label, p in (
        ("Base qwen3.5:9b", OUT / "v2/strategic_base/summary.json"),
        ("v1 chess-coach", OUT / "v2/strategic_v1/summary.json"),
        (f"{tag} candidate", OUT / f"v2/strategic_{tag}/summary.json"),
    ):
        d = load_json(p)
        if d:
            ov = d["overall"]
            bm = {k: v["passed"] for k, v in d["by_mode"].items()}
            print(f"  {label:18s}: {ov['passed']:2d}/100 | mean {ov['mean']}/5 | crit {ov['critical']:2d} | modes {bm}")
        else:
            print(f"  {label:18s}: pending manual/rubric scoring in outputs/v2/strategic_{tag}/manual.tsv")

    print("\n=== V2 ACCEPTANCE CRITERIA ===")
    print(json.dumps(ACCEPTANCE, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Local Ollama model tag, e.g. chess-coach-qwen35:v2")
    p.add_argument("--tag", default="v2")
    p.add_argument("--compare-only", action="store_true")
    args = p.parse_args()
    if not args.compare_only:
        eval_dev21(args.model, f"dev21_{args.tag}")
        run_strategic_eval(args.model, OUT / f"v2/strategic_{args.tag}")
    print_comparison(args.tag)


if __name__ == "__main__":
    main()
