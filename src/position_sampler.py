import csv
import io
import json
import random
import zstandard as zstd
import chess

from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data/raw/lichess_db_puzzle.csv.zst"

OUTPUT_DIR = ROOT / "data/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "sampled_puzzles.json"

THEMES = [
    "fork",
    "pin",
    "deflection",
    "clearance",
    "interference",
    "smotheredMate",
    "quietMove",
    "zugzwang"
]

TARGET_PER_THEME = 25
POOL_PER_THEME = 250

random.seed(42)

candidates = defaultdict(list)
seen_positions = set()
seen_games = set()


def extract_puzzle(row):

    rating = int(row["Rating"])
    popularity = int(row["Popularity"])
    attempts = int(row["NbPlays"])
    deviation = int(row["RatingDeviation"])

    if not 800 <= rating <= 2400:
        return None

    if popularity < 80:
        return None

    if attempts < 100:
        return None

    if deviation > 100:
        return None

    themes = row["Themes"].split()

    matching_themes = [
        theme for theme in THEMES
        if theme in themes
        and len(candidates[theme]) < POOL_PER_THEME
    ]

    if not matching_themes:
        return None

    moves = row["Moves"].split()

    if not 3 <= len(moves) - 1 <= 7:
        return None

    board = chess.Board(row["FEN"])

    if not board.is_valid():
        return None

    # Apply the opponent's preceding move
    preceding_move = board.parse_uci(moves[0])

    if preceding_move not in board.legal_moves:
        return None

    previous_san = board.san(preceding_move)
    board.push(preceding_move)

    position_fen = board.fen()

    position_key = " ".join(
        position_fen.split()[:4]
    )

    game_url = row["GameUrl"]

    game_id = (
        game_url.split("lichess.org/")[-1]
        .removeprefix("game/")
        .split("/")[0]
        .split("#")[0][:8]
    )

    if position_key in seen_positions:
        return None

    if game_id in seen_games:
        return None

    side = "White" if board.turn else "Black"

    solution_san = []

    for move in moves[1:]:

        chess_move = chess.Move.from_uci(move)

        if chess_move not in board.legal_moves:
            return None

        solution_san.append(board.san(chess_move))
        board.push(chess_move)

    # Prioritize underrepresented themes
    primary_theme = min(
        matching_themes,
        key=lambda t: len(candidates[t])
    )

    seen_positions.add(position_key)
    seen_games.add(game_id)

    return {
        "puzzle_id": row["PuzzleId"],
        "rating": rating,
        "popularity": popularity,
        "attempts": attempts,
        "rating_deviation": deviation,
        "primary_theme": primary_theme,
        "all_themes": themes,
        "original_fen": row["FEN"],
        "fen": position_fen,
        "side_to_move": side,
        "previous_move": previous_san,
        "previous_move_uci": moves[0],
        "solution_uci": moves[1:],
        "solution_san": solution_san,
        "solution_length": len(solution_san),
        "final_fen": board.fen(),
        "game_id": game_id,
        "game_url": game_url,
        "opening_tags": row.get("OpeningTags", "")
    }


def main():

    scanned = 0
    invalid = 0

    with open(INPUT_FILE, "rb") as file:

        decompressor = zstd.ZstdDecompressor()

        with decompressor.stream_reader(file) as stream:

            reader = csv.DictReader(
                io.TextIOWrapper(
                    stream,
                    encoding="utf-8-sig"
                )
            )

            for row in reader:

                scanned += 1

                try:
                    puzzle = extract_puzzle(row)

                except (ValueError, IndexError):
                    invalid += 1
                    continue

                if puzzle:
                    theme = puzzle["primary_theme"]
                    candidates[theme].append(puzzle)

                if scanned % 100000 == 0:

                    print(f"\nScanned: {scanned:,}")

                    for theme in THEMES:
                        print(
                            f"{theme}: "
                            f"{len(candidates[theme])}"
                        )

                if all(
                    len(candidates[t]) >= POOL_PER_THEME
                    for t in THEMES
                ):
                    break

    selected = []

    for theme in THEMES:

        pool = candidates[theme]

        count = min(TARGET_PER_THEME, len(pool))

        selected.extend(
            random.sample(pool, count)
        )

    random.shuffle(selected)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(selected, file, indent=4)

    print("\n========== SAMPLING REPORT ==========")

    print(f"Total scanned: {scanned:,}")
    print(f"Parsing errors: {invalid}")
    print(f"Total selected: {len(selected)}")

    for theme in THEMES:
        count = sum(
            p["primary_theme"] == theme
            for p in selected
        )
        print(f"{theme}: {count}")

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()