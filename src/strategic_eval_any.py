"""Run any local Ollama model on the frozen 100 strategic dev prompts into a separate output dir.

Preserves src/strategic_eval.py and outputs/v2/strategic_v1/ untouched.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .preflight import OPTS, OUT, digest, local, read, save

DATA = OUT / "v2/strategic_dev_100"
EXPECTED_PROMPTS_SHA = "5ed5b80f01f99489ba2440e6b8907c535bd5d2c93ea3fbf4a7e4a461537f8fbc"


def load_prompts() -> list[dict]:
    path = DATA / "prompts_only.jsonl"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != EXPECTED_PROMPTS_SHA:
        raise RuntimeError(f"Frozen prompts_only.jsonl SHA changed: {actual}")
    rows = read(path)
    if len(rows) != 100 or not all([m["role"] for m in r["messages"]] == ["system", "user"] for r in rows):
        raise RuntimeError("Invalid strategic prompts_only.jsonl")
    return rows


def run_eval(model: str, dest: Path) -> None:
    rows = load_prompts()
    models = local("tags")["models"]
    info = next((m for m in models if m["name"] == model and not m.get("remote_model")), None)
    if info is None:
        raise SystemExit(f"Local Ollama model '{model}' not found. Installed: {[m['name'] for m in models]}")
    model_digest = info["digest"]
    (dest / "raw").mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows, 1):
        uid = r["uid"]
        assert uid == f"SV{i:03d}"
        out_path = dest / "raw" / f"{uid}.json"
        meta = dict(
            uid=uid,
            mode=r["mode"],
            model=model,
            model_digest=model_digest,
            options=OPTS,
            think=False,
            prompt=digest(r["messages"]),
        )
        if out_path.exists():
            cached = json.loads(out_path.read_bytes())
            assert all(cached[k] == v for k, v in meta.items()), f"Cache mismatch on {uid}"
            continue
        t0 = time.perf_counter()
        res = local(
            "chat",
            dict(model=model, messages=r["messages"], stream=False, think=False, options=OPTS, keep_alive="5m"),
        )
        dt = time.perf_counter() - t0
        save(
            out_path,
            dict(
                **meta,
                seconds=dt,
                raw=res["message"]["content"],
                reason=res.get("done_reason"),
                tokens=res.get("eval_count"),
                prompt_tokens=res.get("prompt_eval_count"),
            ),
        )
        if i % 10 == 0 or i == 1:
            print(f"[{i:03d}/100] {uid} ({r['mode']}) {dt:.2f}s", flush=True)
    print(f"Finished 100/100 strategic prompts for {model} ({model_digest[:12]}) -> {dest}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate any local Ollama model on strategic_dev_100")
    p.add_argument("--model", required=True, help="Ollama model name, e.g. qwen3.5:9b")
    p.add_argument("--out", required=True, type=Path, help="Output folder, e.g. outputs/v2/strategic_base")
    args = p.parse_args()
    run_eval(args.model, args.out)
