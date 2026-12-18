"""Freeze the local sample against the separate starter sets."""
import hashlib
import json
import random
from pathlib import Path

from .puzzle_validation import ROOT, check, validate
from .starter_helpers import board_for, play
from .test_stockfish import save

OUT = ROOT / "outputs"
STARTER = Path.home() / "Downloads/Chess_Coach_Start/data"


def keys(board, game, puzzle, lines):
    def position(b):
        return "fen:" + " ".join(b.fen().split()[:4])
    seen = {position(board)}
    if game:
        seen.add("game:" + game)
    if puzzle:
        seen.add("puzzle:" + puzzle)
    for moves in lines:
        copy = board.copy()
        for move in moves:
            play(copy, move)
            seen.add(position(copy))
    return seen


def local_keys(row):
    board = board_for(dict(start=row["original_fen"], moves=[row["previous_move_uci"]]))
    return keys(board, row["game_id"], row["puzzle_id"], [row["solution_uci"]])


def external(directory):
    sets, hashes, ids = {}, {}, {}
    for name in ("demo", "practice", "holdout"):
        raw = (directory / (name + ".json")).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        sets[name], ids[name] = set(), []
        for item in json.loads(raw):
            audit, meta, uid = item["audit"], item["meta"], item["uid"]
            board = board_for(audit["source"])
            lines = [meta.get("solution") or []] + [v["pv"] for v in audit["high"]]
            if audit.get("contrast"):
                lines.append(audit["contrast"]["other"][-1]["pv"])
            sets[name].update(keys(board, meta.get("group"), uid[1:] if uid.startswith("p") else None, lines))
            ids[name].append(uid)
    check(len(set(ids["holdout"])) == 50, "expected 50 holdouts")
    check(not sets["holdout"] & (sets["practice"] | sets["demo"]), "starter holdout overlap")
    return sets, hashes, ids["holdout"]


def partition(rows, sets, seed):
    rng = random.Random(seed)
    excluded, buckets, seen = {}, {}, set()
    for row in rows:
        uid = row["puzzle_id"]
        tokens = local_keys(row)
        reasons = [name for name, block in sets.items() if tokens & block]
        if tokens & seen:
            reasons.append("local overlap")
        if reasons:
            excluded[uid] = reasons
            continue
        seen.update(tokens)
        buckets.setdefault(row["primary_theme"], []).append(uid)
    train, dev = [], []
    for theme in sorted(buckets):
        group = buckets[theme]
        rng.shuffle(group)
        n = round(len(group) / 5)
        dev.extend(group[:n])
        train.extend(group[n:])
    return train, dev, excluded


def freeze(seed=42, directory=STARTER):
    rows, report = validate()
    check(report["valid"] == len(rows), "invalid sample")
    sets, hashes, holdout = external(directory)
    train, dev, excluded = partition(rows, sets, seed)
    check(not any("holdout" in excluded.get(r["puzzle_id"], []) for r in rows[:5]),
          "previously inspected holdout found")
    manifest = dict(seed=seed, sample=report["sha256"], starter=hashes, holdout=holdout,
                    train=train, dev=dev, excluded=excluded,
                    counts=dict(train=len(train), dev=len(dev), excluded=len(excluded), holdout=len(holdout)))
    folder = OUT / f"split_{seed}"
    path = folder / "manifest.json"
    if path.exists():
        check(json.loads(path.read_bytes()) == manifest, "frozen split differs")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        save(folder / "validation.json", report)
        save(path, manifest)
    print(manifest["counts"], excluded)
    return manifest
