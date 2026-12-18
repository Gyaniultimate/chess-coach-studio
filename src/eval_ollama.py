"""Evaluate any local Ollama model on the 21 unseen split_42 dev positions."""

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from .colab_prep import BUNDLE_DIR
from .preflight import OPTS, local
from .prepare import checks, digest
from .review import read
from .splits import OUT
from .test_stockfish import save


def eval_dev21(model_name: str, tag: str, eval_path: Path = BUNDLE_DIR / "dev_eval_21.jsonl") -> dict:
    rows = read(eval_path)
    out_dir = OUT / "dev_eval" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tags = local("tags")["models"]
    model_info = next((m for m in tags if m["name"] == model_name), None)
    if model_info is None:
        available = [m["name"] for m in tags]
        raise SystemExit(f"Ollama model '{model_name}' not found. Installed: {available}")

    results = []
    for i, item in enumerate(rows, 1):
        uid = item["uid"]
        dest = out_dir / f"{uid}.json"
        if dest.exists():
            rec_out = json.loads(dest.read_bytes())
        else:
            t0 = time.perf_counter()
            resp = local(
                "chat",
                {
                    "model": model_name,
                    "messages": item["messages"],
                    "format": item["schema"],
                    "stream": False,
                    "options": OPTS,
                    "think": False,
                    "keep_alive": "60s",
                },
            )
            elapsed = time.perf_counter() - t0
            raw = resp["message"]["content"]
            errors = checks.verify(item["rec"], raw)
            rec_out = {
                "uid": uid,
                "theme": item["primary_theme"],
                "side": item["side"],
                "prompt_sha256": digest(item["messages"]),
                "raw": raw,
                "errors": errors,
                "passed": not errors,
                "seconds": elapsed,
                "prompt_tokens": resp.get("prompt_eval_count"),
                "generated": resp.get("eval_count"),
                "reason": resp.get("done_reason"),
            }
            save(dest, rec_out)
        results.append(rec_out)
        print(
            f"[{i:02d}/{len(rows)}] {uid} ({item['primary_theme']}) "
            f"{'PASS' if rec_out['passed'] else 'FAIL'} {rec_out['seconds']:.2f}s",
            flush=True,
        )

    times = [r["seconds"] for r in results]
    summary = {
        "model": model_name,
        "model_digest": model_info.get("digest"),
        "tag": tag,
        "count": len(results),
        "passed": sum(r["passed"] for r in results),
        "pass_rate": round(sum(r["passed"] for r in results) / len(results), 4),
        "schema_pass": sum(
            not any(e.startswith(("invalid JSON", "wrong JSON")) for e in r["errors"]) for r in results
        ),
        "median_seconds": round(statistics.median(times), 2),
        "total_seconds": round(sum(times), 2),
        "passes_by_theme": dict(Counter(r["theme"] for r in results if r["passed"])),
        "top_errors": Counter(e for r in results for e in r["errors"]).most_common(10),
    }
    save(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate local Ollama model on 21 unseen dev positions")
    p.add_argument("--model", required=True, help="Ollama model tag, e.g. qwen3.5:9b or chess-coach-qwen35:v1")
    p.add_argument("--tag", required=True, help="Output folder name under outputs/dev_eval/")
    args = p.parse_args()
    eval_dev21(args.model, args.tag)
