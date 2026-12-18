import csv
import io
import zstandard as zstd
import chess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data/raw/lichess_db_puzzle.csv.zst"

with open(FILE, "rb") as file:
    decompressor = zstd.ZstdDecompressor()

    with decompressor.stream_reader(file) as stream:
        reader = csv.DictReader(
            io.TextIOWrapper(stream, encoding="utf-8-sig")
        )

        for i, puzzle in enumerate(reader):
            if i == 5:
                break

            board = chess.Board(puzzle["FEN"])
            moves = puzzle["Moves"].split()

            # Apply opponent's preceding move
            board.push_uci(moves[0])

            print("\n" + "=" * 60)
            print("Puzzle ID:", puzzle["PuzzleId"])
            print("Rating:", puzzle["Rating"])
            print("Themes:", puzzle["Themes"])
            print("FEN:", board.fen())
            print("Turn:", "White" if board.turn else "Black")

            print("\nPosition:")
            print(board)

            print("\nSolution:")

            for move in moves[1:]:
                chess_move = chess.Move.from_uci(move)

                if chess_move not in board.legal_moves:
                    raise ValueError(f"Illegal move: {move}")

                print(board.san(chess_move), end=" ")
                board.push(chess_move)

            print("\n")