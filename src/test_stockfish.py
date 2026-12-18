"""Run the five-position local diagnostic only when explicitly invoked."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import time
from datetime import datetime
from pathlib import Path

import chess
import chess.engine

if __package__:
    from .puzzle_validation import ROOT, check, reconstruct, validate
else:
    from puzzle_validation import ROOT, check, reconstruct, validate

DEPTH = 18
MULTIPV = 3
OPTIONS = {"Threads": 2, "Hash": 256}


def engine_path(explicit=None):
    selected = explicit or os.getenv("STOCKFISH")
    if selected:
        return Path(shutil.which(selected) or selected).resolve(strict=True)
    for path in sorted((ROOT / "engines").glob("stockfish*.exe")):
        return path
    found = shutil.which("stockfish")
    if not found:
        raise FileNotFoundError("Supply --engine PATH")
    return Path(found)


def pack(info, board, side):
    score = info["score"].pov(side)
    value = {"mate": score.mate()} if score.is_mate() else {"cp": score.score()}
    check(info.get("pv"), "missing variation")
    replay = board.copy()
    san = []
    for move in info["pv"]:
        check(move in replay.legal_moves, "illegal engine move " + move.uci())
        if len(san) < 6:
            san.append(replay.san(move))
        replay.push(move)
    return dict(score=value, depth=info.get("depth"), nodes=info.get("nodes"),
                bound=bool(info.get("upperbound") or info.get("lowerbound")),
                pv=[m.uci() for m in info["pv"]], san=san)


def delta(a, b):
    if any(not x or x["bound"] or x["score"].get("cp") is None for x in (a, b)):
        return None
    return a["score"]["cp"] - b["score"]["cp"]


def probe(engine, row):
    before, board = reconstruct(row)
    limit = chess.engine.Limit(depth=DEPTH)
    # A fresh game token resets engine search history while preserving board moves.
    def single(position):
        return pack(engine.analyse(position, limit, game=object()), position, board.turn)

    prev = single(before)
    now = single(board)
    count = min(MULTIPV, board.legal_moves.count())
    infos = engine.analyse(board, limit, game=object(), multipv=count)
    lines = [pack(i, board, board.turn) for i in infos]
    check(len(lines) == count, "incomplete MultiPV")
    return dict(side=row["side_to_move"], previous=row["previous_move"], before=prev, after=now,
                variations=lines, swing_cp=delta(now, prev),
                gap_cp=delta(lines[0], lines[1]) if count > 1 else None,
                solution=row["solution_san"], agrees=lines[0]["pv"][0] == row["solution_uci"][0])


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine")
    args = parser.parse_args()
    run = ROOT / "outputs" / datetime.now().strftime("benchmark_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    print(run)
    rows, report = validate()
    save(run / "validation.json", report)
    check(not report["errors"] and not any(report["duplicates"].values()), "inspect validation.json")
    path = engine_path(args.engine)
    results = []
    with chess.engine.SimpleEngine.popen_uci(str(path), timeout=120) as engine:
        engine.configure(OPTIONS)
        save(run / "manifest.json", dict(engine=engine.id, executable=path.name,
             sha256=hashlib.sha256(path.read_bytes()).hexdigest(), options=OPTIONS,
             network=engine.options["EvalFile"].default if "EvalFile" in engine.options else None,
             depth=DEPTH, multipv=MULTIPV, chess=chess.__version__, sample=report["sha256"],
             perspective="solver", limit=5))
        with (run / "searches.jsonl").open("x", encoding="utf-8") as out:
            for row in rows[:5]:
                item = dict(uid=row["puzzle_id"])
                start = time.perf_counter()
                try:
                    item.update(probe(engine, row))
                except (ValueError, KeyError, chess.engine.EngineError, TimeoutError) as exc:
                    item["error"] = repr(exc)
                item["seconds"] = time.perf_counter() - start
                results.append(item)
                print(json.dumps(item), file=out, flush=True)
                print(item["uid"], item.get("error", item.get("agrees")), item["seconds"], flush=True)
    ok = [r for r in results if "error" not in r]
    times = [r["seconds"] for r in ok]
    summary = dict(completed=len(ok), errors=[r for r in results if "error" in r],
                   agreements=sum(r["agrees"] for r in ok),
                   mismatches=[r["uid"] for r in ok if not r["agrees"]])
    if times:
        summary.update(total_seconds=sum(times), median_seconds=statistics.median(times),
                       max_seconds=max(times), mean_seconds=statistics.mean(times),
                       estimated_200_seconds=200 * statistics.mean(times))
    save(run / "summary.json", summary)
    print(summary)
    if len(ok) != 5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
