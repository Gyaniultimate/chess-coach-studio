"""Read-only validation of the sampled Lichess snapshot."""
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import chess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data/processed/sampled_puzzles.json"
NUMBERS = "rating popularity attempts rating_deviation solution_length".split()
LISTS = "all_themes solution_uci solution_san".split()
STRINGS = ("puzzle_id primary_theme original_fen fen side_to_move previous_move "
           "previous_move_uci final_fen game_id game_url opening_tags").split()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def reconstruct(row):
    before = chess.Board(row["original_fen"])
    check(before.is_valid(), "invalid original board")
    move = before.parse_uci(row["previous_move_uci"])
    check(move in before.legal_moves and before.san(move) == row["previous_move"], "preceding move")
    board = before.copy()
    board.push(move)
    check(board.fen() == row["fen"] and not board.is_game_over(), "solver FEN or terminal")
    check(row["side_to_move"] == ("White" if board.turn else "Black"), "turn")
    return before, board


def validate_row(row):
    for key in NUMBERS:
        check(type(row[key]) is int, key)
    for key in STRINGS:
        check(isinstance(row[key], str) and (row[key] or key == "opening_tags"), key)
    for key in LISTS:
        check(isinstance(row[key], list) and all(isinstance(v, str) for v in row[key]), key)
    check(800 <= row["rating"] <= 2400 and row["popularity"] >= 80
          and row["attempts"] >= 100 and row["rating_deviation"] <= 100, "sampling filters")
    check(row["primary_theme"] in row["all_themes"], "theme")
    game = urlsplit(row["game_url"]).path.strip("/").removeprefix("game/").split("/")[0][:8]
    check(len(game) == 8 and game == row["game_id"], "game ID")
    _, board = reconstruct(row)
    check(3 <= row["solution_length"] == len(row["solution_uci"]) == len(row["solution_san"]) <= 7,
          "solution length")
    for uci, san in zip(row["solution_uci"], row["solution_san"]):
        move = board.parse_uci(uci)
        check(move in board.legal_moves and board.san(move) == san, "solution " + uci)
        board.push(move)
    check(board.fen() == row["final_fen"], "final FEN")


def validate(path=DATA):
    raw = path.read_bytes()
    rows = json.loads(raw)
    check(isinstance(rows, list) and rows, "expected nonempty array")
    errors = []
    valid = []
    for index, row in enumerate(rows):
        try:
            validate_row(row)
            valid.append(row)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            errors.append(dict(index=index, reason=str(exc)))
    counts = {key: Counter(r[key] for r in valid)
              for key in ("primary_theme", "side_to_move", "solution_length")}
    duplicates = {}
    for key in ("puzzle_id", "game_id", "fen"):
        counter = Counter(" ".join(r[key].split()[:4]) if key == "fen" else r[key] for r in valid)
        duplicates[key] = [v for v, n in counter.items() if n > 1]
    ratings = [r["rating"] for r in valid]
    return rows, dict(sha256=hashlib.sha256(raw).hexdigest(), total=len(rows), valid=len(valid),
                      errors=errors, duplicates=duplicates, counts=counts,
                      rating_min_median_max=[min(ratings), statistics.median(ratings), max(ratings)]
                      if ratings else [], rating_by_100=Counter(v // 100 * 100 for v in ratings))


if __name__ == "__main__":
    print(json.dumps(validate()[1], indent=2))
