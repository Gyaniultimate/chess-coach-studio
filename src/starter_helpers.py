"""Helpers adapted from Chess_Coach_Start/search.py."""
import chess

def play(b, token):
    m = b.parse_san(token)
    if not b.is_legal(m) or b.is_game_over():
        raise ValueError("Invalid move: " + token)
    b.push(m)


def board_for(source):
    b = chess.Board(source["start"])
    if not b.is_valid():
        raise ValueError("Invalid FEN")
    for u in source.get("moves", []):
        play(b, u)
    return b


def gap(a, b):
    return a["cp"] - b["cp"] if "cp" in a and "cp" in b else None


def reliable(low, high, limit=75):
    d = gap(low["score"], high["score"])
    return not (low["bound"] or high["bound"]) and (
        abs(d) <= limit if d is not None else low["score"] == high["score"]
    )


def tier(a, b):
    d = gap(a, b)
    if d is None:
        return "mate comparison"
    if d < 0:
        return "unstable"
    return "close" if d < 30 else "clear" if d < 150 else "sharp"


def suggest(b, best):
    """Heuristic candidate only. Never represent this as a recorded human error."""
    prev = b.peek() if b.move_stack else None

    def priority(m):
        recapture = bool(prev and m.to_square == prev.to_square and b.is_capture(m))
        v = b.piece_type_at(m.to_square) or 0
        return (recapture, b.gives_check(m), b.is_capture(m), v, m.uci())

    us = [
        m for m in b.legal_moves if m != best and (b.is_capture(m) or b.gives_check(m))
    ]
    return max(us, key=priority) if us else None



