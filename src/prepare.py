"""Make replayable facts, clean prompts and a local-only model baseline."""
import argparse
import hashlib
import json
import sqlite3
import urllib.request
from collections import Counter
from pathlib import Path

from .coach import checks, facts, generate
from .puzzle_validation import check, validate
from .splits import OUT
from .test_stockfish import save


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, items):
    text = "".join(json.dumps(i, ensure_ascii=False)+"\n" for i in items)
    if path.exists():
        check(text == path.read_text(encoding="utf8"), "changed evidence " + str(path))
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf8")
    temp.replace(path)


def adapt(row, result):
    low, high = result["rounds"][-2:]
    contrast = None
    if "C" in high:
        contrast = dict(origin=high["origin"], chosen=[low["A"], high["A"]],
                        other=[low["C"], high["C"]], reliable=not result["blockers"]["choice"])
    plies = max(6, row["solution_length"])
    pv = high["ranked"][0]["pv"]
    board = facts.board_for(dict(start=row["original_fen"], moves=[row["previous_move_uci"]]))
    for i, uci in enumerate(pv[:10], 1):
        m = board.parse_uci(uci)
        tactical = board.is_capture(m) or board.is_check() or board.gives_check(m) or m.promotion
        board.push(m)
        if i >= plies and not board.is_game_over() and tactical:
            plies = i + 1
    return dict(source=dict(start=row["original_fen"], moves=[row["previous_move_uci"]]),
                high=high["ranked"], low=low["ranked"], issues=result["issues"],
                contrast=contrast, parent=None, plies=min(10, plies))


def collect(root, partial=False):
    manifest = json.loads((root/"manifest.json").read_bytes())
    split = json.loads((OUT/"split_42/manifest.json").read_bytes())
    rows, report = validate()
    check(digest(split)==manifest["split_hash"] and report["sha256"]==manifest["sample"], "source changed")
    check(set(manifest["ids"])==set(split["train"]+split["dev"]), "unexpected IDs")
    if partial:
        with sqlite3.connect((OUT/"engine.sqlite").as_uri()+"?mode=ro", uri=True) as db:
            records = {uid:json.loads(s) for uid,s in db.execute(
                "SELECT uid,evidence FROM puzzles WHERE run=?", (digest(manifest),))}
    else:
        records = {r["uid"]: r for r in map(json.loads,(root/"searches.jsonl").read_text().splitlines())}
        check(set(records)==set(manifest["ids"]), "batch incomplete")
    for row in rows:
        uid = row["puzzle_id"]
        if uid not in records or uid not in manifest["ids"]:
            continue
        r = records[uid]
        rec = adapt(row, r)
        reasons = list(rec["issues"])
        if rec["high"][0]["pv"][0] != row["solution_uci"][0]:
            reasons.append("solution disagreement")
        yield uid, "train" if uid in split["train"] else "dev", row, rec, reasons


def baseline(root, limit):
    folder = root/"baseline_v2"
    folder.mkdir(exist_ok=True)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            "http://127.0.0.1:11434/api/tags", timeout=8) as f:
        model = next(m for m in json.load(f)["models"] if m["name"]==generate.MODEL)
    selected = [x for x in collect(root, True) if x[1]=="dev" and not x[-1]][:limit]
    check(len(selected)==limit, "wait for more eligible development cases")
    for uid, _, row, rec, _ in selected:
        path = folder/(uid+".json")
        if not path.exists():
            result = generate.generate(rec)
            result.update(uid=uid, prompt=digest(generate.messages(rec)), revision=model["digest"],
                          model=model["name"], errors=checks.verify(rec, result["raw"]))
            save(path,result)
        data = json.loads(path.read_bytes())
        print(uid, data["seconds"], data["errors"], flush=True)


def prepare(root):
    frames, prompts, review = [], [], []
    stats = {}
    for uid, split, row, rec, reasons in collect(root):
        ev = facts.events(rec)
        if rec["contrast"] and "C" not in ev:
            board = facts.board_for(rec["source"])
            ev["C"] = facts.facts_line(board, rec["contrast"]["other"][-1]["pv"][:3], "C")
        for branch, line in ev.items():
            board = facts.board_for(rec["source"])
            for e in line:
                check(board.fen()==e["pre_fen"], "pre-frame")
                board.push_san(e["san"])
                check(board.fen()==e["fen"] and board.peek().uci()==e["uci"], "frame mismatch")
            if branch in ("A","C") and len(line)<3 and not board.is_game_over():
                reasons.append("short continuation")
        frames.append(dict(uid=uid, split=split, events=ev, reasons=reasons))
        counts = stats.setdefault(row["primary_theme"], Counter())
        counts["total"] += 1
        counts["agreed"] += int("solution disagreement" not in reasons)
        if reasons:
            review.append(dict(uid=uid, reasons=reasons))
            continue
        counts["eligible"] += 1
        messages = generate.messages(rec)
        text = json.dumps(messages)
        check(all(s not in text for s in (row["fen"], row["original_fen"], uid,
              "primary_theme", "all_themes", "review_cue", "solution_uci")), "prompt leakage")
        prompts.append(dict(uid=uid, split=split, messages=messages, prompt=digest(messages)))
    for name, rows in (("facts",frames),("prompts",prompts),("engine_review",review)):
        write(root/(name+".jsonl"),rows)
    result = dict(themes=stats, frames=len(frames), review=len(review),
                  prompts=Counter(p["split"] for p in prompts), plies=sum(
                      len(v) for f in frames for v in f["events"].values()))
    save(root/"preparation.json", result)
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["facts","baseline"])
    p.add_argument("root", type=Path)
    p.add_argument("--limit", type=int, choices=[5,20], default=5)
    args = p.parse_args()
    if args.action=="facts":
        prepare(args.root)
    else:
        baseline(args.root,args.limit)


