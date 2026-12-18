"""Local pilot or explicit batch. Run from project root with python -m src.pipeline."""
import argparse
import hashlib
import json
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

import chess.engine

from .analysis import Ledger, OPTIONS, analyse, evaluate
from .puzzle_validation import check, validate
from .splits import freeze, OUT, STARTER
from .test_stockfish import engine_path, save


def checkpoint(ledger, run, row, nodes):
    uid = row["puzzle_id"]
    cached = ledger.db.execute("SELECT evidence FROM puzzles WHERE run=? AND uid=?", (run, uid)).fetchone()
    if cached:
        return evaluate(json.loads(cached[0]))
    start = time.perf_counter()
    record = analyse(ledger.probe, row, nodes)
    record["seconds"] = time.perf_counter() - start
    with ledger.db:
        ledger.db.execute("INSERT INTO puzzles VALUES(?,?,?)", (run, uid, json.dumps(record)))
    return record


def pilot(args):
    split = freeze(args.seed, args.starter)
    rows, report = validate()
    eligible = set(split["train"] + split["dev"])
    selected = [r for r in rows if r["puzzle_id"] in eligible] if args.action == "batch" else rows[:args.limit]
    check(all(r["puzzle_id"] in eligible for r in selected), "pilot includes excluded puzzle")
    path = engine_path(args.engine)
    with chess.engine.SimpleEngine.popen_uci(str(path), timeout=120) as engine:
        engine.configure(OPTIONS)
        config = dict(version=2, engine=engine.id, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      network=engine.options["EvalFile"].default, options=OPTIONS, chess=chess.__version__)
        manifest = dict(config=config, nodes=args.nodes, split=args.seed, sample=report["sha256"],
                        split_hash=hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest(),
                        ids=[r["puzzle_id"] for r in selected], perspective="solver")
        key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        root = OUT / (("batch_" if args.action == "batch" else "pilot_") + key[:16])
        if root.exists() and not args.resume:
            raise ValueError("Existing pilot. Use --resume")
        root.mkdir(exist_ok=True)
        if (root / "manifest.json").exists():
            check(json.loads((root / "manifest.json").read_bytes()) == manifest, "manifest changed")
        else:
            save(root / "manifest.json", manifest)
            save(root / "validation.json", report)
        ledger = Ledger(OUT / "engine.sqlite", engine, config)
        with closing(ledger.db):
            records = []
            start = time.perf_counter()
            for row in selected:
                record = checkpoint(ledger, key, row, args.nodes)
                records.append(record)
                print(record["uid"], record["choice_cp"], record["issues"], flush=True)
            target = root / ("searches.jsonl" if args.action == "batch" else "comparisons_v2.jsonl")
            content = "".join(json.dumps(r) + "\n" for r in records)
            if target.exists():
                check(target.read_text(encoding="utf8") == content, "saved evidence differs")
            else:
                temp = root / "searches.tmp"
                temp.write_text(content, encoding="utf8")
                temp.replace(target)
            summary = dict(completed=len(records), engine_calls=ledger.calls, cache_hits=ledger.hits,
                           elapsed=time.perf_counter()-start,
                           retries=[r["uid"] for r in records if r["retry_reasons"]],
                           review=[r["uid"] for r in records if r["issues"]])
            filename = "summary.json" if not (root/"summary.json").exists() else datetime.now().strftime("resume_%Y%m%d_%H%M%S_%f.json")
            save(root / filename, summary)
            print(root, summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["split", "analyse", "batch"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--starter", type=Path, default=STARTER)
    parser.add_argument("--engine")
    parser.add_argument("--nodes", type=int, default=180000)
    parser.add_argument("--limit", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    check(args.nodes >= 20000, "minimum 20000 nodes")
    if args.action == "split":
        freeze(args.seed, args.starter)
    else:
        pilot(args)


if __name__ == "__main__":
    main()


