"""Independent engine probes, durable search cache and stability checks."""
import hashlib
import json
import sqlite3
import time

import chess.engine

from .puzzle_validation import check
from .iterations import search
from .puzzle_validation import reconstruct
from .starter_helpers import reliable, suggest, tier
from .test_stockfish import pack, delta

OPTIONS = {"Threads": 1, "Hash": 64}


class Ledger:
    def __init__(self, path, engine, config):
        self.engine, self.config = engine, config
        self.db = sqlite3.connect(path)
        self.calls = self.hits = 0
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS attempts(
              id INTEGER PRIMARY KEY, key TEXT, request TEXT, seconds REAL, error TEXT, result TEXT);
            CREATE INDEX IF NOT EXISTS lookup ON attempts(key);
            CREATE TABLE IF NOT EXISTS puzzles(
              run TEXT, uid TEXT, evidence TEXT, PRIMARY KEY(run,uid));
        """)

    def probe(self, board, side, budget, k=1, move=None):
        req = dict(config=self.config, rules=board.uci_variant, start=board.root().fen(),
                   history=[m.uci() for m in board.move_stack], fen=board.fen(), pov=side,
                   nodes=budget, multipv=k, root=move.uci() if move else None)
        raw = json.dumps(req, sort_keys=True)
        key = hashlib.sha256(raw.encode()).hexdigest()
        cached = self.db.execute("SELECT result FROM attempts WHERE key=? AND result IS NOT NULL",
                                 (key,)).fetchone()
        if cached:
            self.hits += 1
            return json.loads(cached[0])
        start = time.perf_counter()
        result, error = None, "interrupted"
        self.calls += 1
        try:
            infos = search(self.engine, board, budget, k, move)
            lines = [dict(pack(info, board, side), iteration=info["iteration"]) for info in infos]
            check(len(lines) == k, "missing variation")
            check(not move or lines[0]["pv"][0] == move.uci(), "wrong forced move")
            result, error = json.dumps(lines), None
            return lines
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            with self.db:
                self.db.execute("INSERT INTO attempts(key,request,seconds,error,result) VALUES(?,?,?,?,?)",
                                (key, raw, time.perf_counter()-start, error, result))


def alternative(board, ranked, specified=None, played=None):
    best = board.parse_uci(ranked[0]["pv"][0])
    for token, origin in ((specified, "specified"), (played, "played")):
        if token:
            move = board.parse_san(token)
            check(move in board.legal_moves, "illegal choice")
            if move != best:
                return move, origin
    move = suggest(board, best)
    if move:
        return move, "heuristic"
    if len(ranked) > 1:
        return board.parse_uci(ranked[1]["pv"][0]), "runner-up"
    return None, None


def round_of_searches(probe, row, budget):
    before, board = reconstruct(row)
    side = board.turn
    ranked = probe(board, side, budget, min(2, board.legal_moves.count()))
    c, origin = alternative(board, ranked, row.get("compare"), row.get("played"))
    result = dict(nodes=budget, ranked=ranked, origin=origin,
                  before=probe(before, side, budget)[0], after=probe(board, side, budget)[0])
    if c:
        best = board.parse_uci(ranked[0]["pv"][0])
        for key, move in (("A", best), ("C", c)):
            result[key] = probe(board, side, budget, move=move)[0]
    return result


def issues(low, high):
    flags = []
    def compare(label, x, y):
        if any(line.get("iteration", {}).get("incomplete") for line in (x, y)):
            flags.append(label + " incomplete iteration")
        elif x["bound"] or y["bound"]:
            flags.append(label + " bound")
        elif not reliable(x, y):
            flags.append(label + (" mate changed" if "mate" in x["score"] or "mate" in y["score"]
                                  else " drift >75cp"))

    for i, (x, y) in enumerate(zip(low["ranked"], high["ranked"])):
        if x["pv"][0] != y["pv"][0]:
            flags.append("rank changed " + str(i+1))
        compare("AB"[i], x, y)
    for key in ("before", "after", "A", "C"):
        if key in high:
            compare("paired " + key if key in ("A", "C") else key, low[key], high[key])
    if len(high["ranked"]) == 2:
        bands = [tier(*(line["score"] for line in r["ranked"])) for r in (low, high)]
        if bands[0] != bands[1] or "unstable" in bands:
            flags.append("gap category changed or reversed")
    for r in (low, high):
        if "C" in r:
            compare("ranked vs paired A", r["ranked"][0], r["A"])
            def score(line):
                s = line["score"]
                return chess.engine.Cp(s["cp"]) if "cp" in s else chess.engine.Mate(s["mate"])
            if score(r["C"]) > score(r["A"]):
                flags.append("paired ranking reversed")
    return sorted(set(flags))


def analyse(probe, row, nodes=180000):
    rounds = [round_of_searches(probe, row, n) for n in (nodes//2, nodes)]
    initial = issues(*rounds)
    if initial:
        rounds.append(round_of_searches(probe, row, nodes*2))
    record = dict(uid=row["puzzle_id"], side=row["side_to_move"], fen=row["fen"],
                  rounds=rounds, retry_reasons=initial)
    return evaluate(record)


def evaluate(record):
    """Keep independent comparisons available when only an unrelated probe fails."""
    rounds = record["rounds"]
    flags = issues(*rounds[-2:])
    last = rounds[-1]
    ranked = last["ranked"]
    groups = {
        "previous": ("before ", "after "),
        "sharpness": ("A ", "B ", "rank changed", "gap "),
        "choice": ("A ", "rank changed 1", "paired ", "ranked vs ")
    }
    blockers = {k: [f for f in flags if f.startswith(prefixes)] for k, prefixes in groups.items()}
    def difference(name, a, b):
        return None if blockers[name] else delta(a, b)
    return dict(record, issues=flags, blockers=blockers,
                previous_cp=difference("previous", last["after"], last["before"]),
                sharpness_cp=difference("sharpness", ranked[0], ranked[1] if len(ranked)>1 else None),
                choice_cp=difference("choice", last.get("A"), last.get("C")))

