"""Local interactive Chess Coach web app (Stockfish 19 + local Ollama chess-coach-qwen35:v1).

Run from project root:
    .\\venv\\Scripts\\python.exe -B -m src.web_app --port 8765
"""

import argparse
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn

from .analysis import OPTIONS, alternative, issues
from .balanced import student_messages
from .coach import checks, facts, generate
from .iterations import search
from .preflight import OPTS, local as ollama_local
from .openings import narrative
from .strategic_live import STRATEGIC_MODES, coach_strategic
from .studio_analysis import PgnReviewManager, analyze_fen_position
from .test_stockfish import delta, engine_path, pack

UI_FILE = Path(__file__).with_name("web_ui.html")
SAMPLE_PGN_FILE = Path(__file__).resolve().parents[1] / "data" / "gukesh_sindarov_wcc2026_g6.pgn"
DEFAULT_MODEL = "chess-coach-qwen35:v1"

LEVELS = {
    "beginner": {"label": "Beginner (~900)", "limit_strength": False, "skill": 1, "limit": {"depth": 4}},
    "casual": {"label": "Casual (~1150)", "limit_strength": False, "skill": 4, "limit": {"depth": 7}},
    "club": {"label": "Club (1350 Elo)", "limit_strength": True, "elo": 1350, "limit": {"time": 0.15}},
    "intermediate": {"label": "Intermediate (1600 Elo)", "limit_strength": True, "elo": 1600, "limit": {"time": 0.2}},
    "strong": {"label": "Strong (1900 Elo)", "limit_strength": True, "elo": 1900, "limit": {"time": 0.25}},
    "master": {"label": "Master (2300 Elo)", "limit_strength": True, "elo": 2300, "limit": {"time": 0.3}},
    "max": {"label": "Max (Stockfish 19)", "limit_strength": False, "skill": 20, "limit": {"nodes": 250000}},
}

def score_to_cp_approx(score: dict) -> int:
    if "mate" in score:
        return 10000 if score["mate"] > 0 else -10000
    return int(score.get("cp", 0))


def score_display(score: dict, pov_white: bool = True) -> dict:
    """Return display label and bar percentage (0..100 for White) from White POV."""
    s = dict(score)
    if not pov_white:
        if "mate" in s:
            s["mate"] = -s["mate"]
        elif "cp" in s:
            s["cp"] = -s["cp"]
    if "mate" in s:
        m = s["mate"]
        label = f"M{abs(m)}" if m > 0 else f"-M{abs(m)}"
        pct = 98.0 if m > 0 else 2.0
        return {"label": label, "white_pct": pct, "score_white": s}
    cp = s.get("cp", 0)
    sign = "+" if cp > 0 else ""
    label = f"{sign}{cp / 100:.2f}"
    # Smooth logistic-like clamp for eval bar
    clamped = max(-900, min(900, cp))
    pct = 50.0 + (clamped / 900.0) * 46.0
    return {"label": label, "white_pct": round(pct, 1), "score_white": s}


def classify_move(best_score: dict, played_score: dict, same_move: bool) -> dict:
    """Classify a player's move from the mover's perspective."""
    if same_move:
        return {"code": "best", "label": "Best Move", "loss_cp": 0, "needs_tactical_coach": False}
    best_cp = score_to_cp_approx(best_score)
    played_cp = score_to_cp_approx(played_score)
    loss = max(0, best_cp - played_cp)
    missed_mate = ("mate" in best_score and best_score["mate"] > 0) and not (
        "mate" in played_score and played_score["mate"] > 0
    )
    allowed_mate = ("mate" in played_score and played_score["mate"] < 0) and not (
        "mate" in best_score and best_score["mate"] < 0
    )
    if missed_mate or allowed_mate or loss >= 220:
        return {"code": "blunder", "label": "Blunder", "loss_cp": loss, "needs_tactical_coach": True}
    if loss >= 110:
        return {"code": "mistake", "label": "Mistake", "loss_cp": loss, "needs_tactical_coach": True}
    if loss >= 55:
        return {"code": "inaccuracy", "label": "Inaccuracy", "loss_cp": loss, "needs_tactical_coach": True}
    if loss >= 20:
        return {"code": "good", "label": "Good", "loss_cp": loss, "needs_tactical_coach": False}
    return {"code": "excellent", "label": "Excellent", "loss_cp": loss, "needs_tactical_coach": False}


def line_frames(start_fen: str, pv_uci: list[str], max_plies: int = 8) -> list[dict]:
    """Convert a UCI PV into clickable SAN + FEN replay frames."""
    board = chess.Board(start_fen)
    frames = [{"san": "Start", "uci": "", "fen": board.fen(), "from": "", "to": ""}]
    for uci in pv_uci[:max_plies]:
        try:
            move = board.parse_uci(uci)
            if move not in board.legal_moves:
                break
            san = board.san(move)
            board.push(move)
            frames.append(
                {
                    "san": san,
                    "uci": uci,
                    "fen": board.fen(),
                    "from": chess.square_name(move.from_square),
                    "to": chess.square_name(move.to_square),
                }
            )
        except Exception:
            break
    return frames


def build_coaching_record(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    played_move: chess.Move | None = None,
    nodes_low: int = 70000,
    nodes_high: int = 140000,
) -> dict:
    """Run Stockfish A/B/C analysis on `board` and return a `board-evidence-1` compatible `rec`."""
    side = board.turn
    k = min(2, board.legal_moves.count())
    low_ranked_raw = search(engine, board, nodes_low, k, None)
    high_ranked_raw = search(engine, board, nodes_high, k, None)
    low_ranked = [dict(pack(i, board, side), iteration=i["iteration"]) for i in low_ranked_raw]
    high_ranked = [dict(pack(i, board, side), iteration=i["iteration"]) for i in high_ranked_raw]

    best_move = board.parse_uci(high_ranked[0]["pv"][0])
    c_move, origin = None, None
    if played_move is not None and played_move != best_move and played_move in board.legal_moves:
        c_move, origin = played_move, "played"
    else:
        c_move, origin = alternative(board, high_ranked)

    contrast = None
    if c_move is not None and c_move != best_move:
        def probe(nodes, move):
            info = search(engine, board, nodes, 1, move)[0]
            return dict(pack(info, board, side), iteration=info["iteration"])

        low_a, high_a = (probe(n, best_move) for n in (nodes_low, nodes_high))
        low_c, high_c = (probe(n, c_move) for n in (nodes_low, nodes_high))
        contrast = {
            "origin": origin,
            "chosen": [low_a, high_a],
            "other": [low_c, high_c],
        }

    rounds = [{"ranked": low_ranked}, {"ranked": high_ranked}]
    if contrast:
        for i, result in enumerate(rounds):
            result.update(A=contrast["chosen"][i], C=contrast["other"][i])
    flags = issues(*rounds)
    if played_move == best_move:
        flags.append("deeper analysis prefers the played move")
    if contrast:
        contrast["reliable"] = not flags

    plies = 6
    pv = high_ranked[0]["pv"]
    sim = board.copy()
    for i, uci in enumerate(pv[:10], 1):
        m = sim.parse_uci(uci)
        tactical = sim.is_capture(m) or sim.is_check() or sim.gives_check(m) or m.promotion
        sim.push(m)
        if i >= plies and not sim.is_game_over() and tactical:
            plies = i + 1

    rec = {
        "source": {"start": board.fen(), "moves": []},
        "high": high_ranked,
        "low": low_ranked,
        "issues": flags,
        "contrast": contrast,
        "parent": None,
        "plies": min(10, plies),
    }
    return rec


def call_ollama(model: str, messages: list[dict], schema: dict, num_predict: int = 380) -> dict:
    opts = dict(OPTS)
    opts["num_predict"] = num_predict
    t0 = time.perf_counter()
    resp = ollama_local(
        "chat",
        {
            "model": model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "options": opts,
            "think": False,
            "keep_alive": "5m",
        },
    )
    return {
        "raw": resp["message"]["content"],
        "seconds": round(time.perf_counter() - t0, 2),
        "tokens": resp.get("eval_count"),
    }


def repair_captures(rec, response):
    """Complete omitted later captures only when all other checks pass."""
    raw = response["raw"]
    errors = checks.verify(rec, raw)
    if not errors or not all(e.startswith("mention {A") for e in errors):
        return response, errors
    answer = json.loads(raw)
    events = {e["id"]: e for e in facts.events(rec)["A"]}
    last = max((int(k[1:]) for k in checks.SLOT.findall(" ".join(answer["commentary"]))
                if k.startswith("A")), default=0)
    for key in sorted((e[9:-1] for e in errors), key=lambda k: int(k[1:])):
        event = events[key]
        if not event["capture"] or int(key[1:]) <= last or key not in answer["forcing_mechanism"]:
            return response, errors
        piece = chess.piece_name(chess.Piece.from_symbol(event["capture"]).piece_type)
        side = "White" if chess.Board(rec["source"]["start"]).turn == (int(key[1:]) % 2 == 1) else "Black"
        answer["commentary"][-1] += f" Later in this line, {side} captures a {piece} with {{{key}}}."
    if checks.verify(rec, answer):
        return response, errors
    return dict(response, raw=json.dumps(answer), repaired=True), []


def coach_tactical(rec: dict, model: str) -> dict:
    """Check both searches before comparing lines or asking the model."""
    if rec["issues"] or not rec["contrast"] or not rec["contrast"]["reliable"]:
        frames = line_frames(rec["source"]["start"], rec["high"][0]["pv"], rec["plies"])
        return dict(mode="tactical_coach", verified=False, pattern="Candidate line",
                    errors=rec["issues"] or ["No reliable comparison"], attempts=0, seconds=0,
                    model="Stockfish", text=f"Consider {frames[1]['san']}. There is no stable comparison yet.",
                    best_san=frames[1]["san"], best_frames=frames, alt_frames=[], alt_san="",
                    eval_best=None, eval_alt=None, delta_cp=None)
    msgs = student_messages(rec)
    schema = generate.shape(rec)
    res = call_ollama(model, msgs, schema, num_predict=420)
    res, errors = repair_captures(rec, res)
    attempts = 1
    total_sec = res["seconds"]

    if errors:
        retry_msgs = msgs + [
            {"role": "assistant", "content": res["raw"]},
            {
                "role": "user",
                "content": (
                    "Fix these exact verification issues and return corrected JSON only: "
                    + "; ".join(errors)
                ),
            },
        ]
        res2 = call_ollama(model, retry_msgs, schema, num_predict=420)
        res2, errors2 = repair_captures(rec, res2)
        attempts = 2
        total_sec = round(total_sec + res2["seconds"], 2)
        if len(errors2) <= len(errors):
            res, errors = res2, errors2

    pattern = "Engine line"
    rendered = "The explanation failed verification. Review the engine moves below."
    if not errors:
        parsed = json.loads(res["raw"])
        pattern = parsed["pattern"]
        rendered = checks.render(rec, parsed)

    ev = facts.events(rec)
    a_line = rec["contrast"]["chosen"][-1] if rec["contrast"] else rec["high"][0]
    c_line = rec["contrast"]["other"][-1] if rec["contrast"] else None
    a_score = a_line["score"]
    c_score = c_line["score"] if c_line else None
    diff_cp = delta(a_line, c_line) if c_line is not None else None
    return {
        "mode": "tactical_coach",
        "model": model,
        "pattern": pattern,
        "text": rendered,
        "verified": len(errors) == 0,
        "repaired": res.get("repaired", False),
        "errors": errors,
        "attempts": attempts,
        "seconds": total_sec,
        "best_san": ev["A"][0]["san"] if ev.get("A") else "",
        "alt_san": ev["C"][0]["san"] if ev.get("C") else "",
        "best_frames": line_frames(rec["source"]["start"], rec["high"][0]["pv"], max_plies=rec["plies"]),
        "alt_frames": (
            line_frames(rec["source"]["start"], rec["contrast"]["other"][-1]["pv"], max_plies=4)
            if rec["contrast"]
            else []
        ),
        "eval_best": a_score,
        "eval_alt": c_score,
        "delta_cp": diff_cp,
    }


def immediate_mate(board, move):
    after = board.copy()
    after.push(move)
    if not after.is_game_over():
        for reply in after.legal_moves:
            end = after.copy()
            end.push(reply)
            if end.is_checkmate():
                return reply
    return None


def opening_warning(board, move):
    """Identify a newly exposed diagonal from an uncastled king."""
    if board.fullmove_number > 4 or board.piece_type_at(move.from_square) != chess.PAWN:
        return ""
    rank = "1" if board.turn else "8"
    if board.king(board.turn) != chess.parse_square("e" + rank):
        return ""
    if move.from_square != (chess.F2 if board.turn else chess.F7):
        return ""
    end = chess.H4 if board.turn else chess.H5
    king = board.king(board.turn)
    after = board.copy()
    after.push(move)
    if chess.between(king, end) & after.occupied:
        return ""
    return (f"Moving the f-pawn opens the diagonal from {chess.square_name(end)} "
            f"to your king on e{rank}. Watch for a queen check along that diagonal.")


def coach_live_move(
    board_before: chess.Board,
    move: chess.Move,
    best_line: dict,
    played_line: dict,
    grade: dict,
    model: str,
) -> dict:
    """Grounded 2-3 sentence commentary for good/opening moves from move 1."""
    mover_side = "White" if board_before.turn else "Black"
    if move not in board_before.legal_moves or played_line["pv"][0] != move.uci():
        raise ValueError("Played move does not match this position")
    san = board_before.san(move)
    after = board_before.copy()
    after.push(move)
    cont_frames = line_frames(board_before.fen(), played_line["pv"], max_plies=5)
    best_frames = line_frames(board_before.fen(), best_line["pv"], max_plies=5)
    name = chess.square_name
    piece = chess.piece_name(board_before.piece_type_at(move.from_square))
    dest = move.to_square
    pattern = "Piece activity"
    if board_before.is_castling(move):
        pattern = "Castling"
        action = "castles kingside" if board_before.is_kingside_castling(move) else "castles queenside"
    elif board_before.is_capture(move):
        pattern = "Capture"
        victim = "pawn" if board_before.is_en_passant(move) else chess.piece_name(board_before.piece_type_at(dest))
        action = f"takes the {victim} with the {piece} from {name(move.from_square)}"
    else:
        action = f"moves the {piece} from {name(move.from_square)} to {name(dest)}"
    if move.promotion:
        pattern = "Promotion"
        action += " and promotes to a " + chess.piece_name(move.promotion)
    text = f"{mover_side} {action} ({san})."
    attacks = after.attacks(dest)
    targets = [sq for sq in attacks if after.color_at(sq) == after.turn]
    centre = [name(sq) for sq in attacks if name(sq) in ("d4","e4","d5","e5")]
    if after.is_checkmate():
        pattern = "Checkmate"
        text += " Checkmate."
    elif after.is_game_over():
        text += " The game ends in a draw."
    elif after.is_check():
        pattern = "Check"
        text += " The opponent must answer the check."
    elif targets:
        sq = max(targets, key=after.piece_type_at)
        text += f" The {chess.piece_name(after.piece_type_at(dest))} attacks the {chess.piece_name(after.piece_type_at(sq))} on {name(sq)}."
    elif centre:
        pattern = "Central control"
        text += " It covers " + " and ".join(centre) + "."
    if len(cont_frames) > 2 and not after.is_game_over():
        reply = "White" if after.turn else "Black"
        text += f" One possible reply for {reply} is {cont_frames[2]['san']}."
    return {
        "mode": "live_commentary",
        "model": "Board + Stockfish",
        "pattern": pattern,
        "text": text,
        "verified": True,
        "errors": [],
        "attempts": 0,
        "seconds": 0,
        "best_san": best_frames[1]["san"] if len(best_frames) > 1 else san,
        "alt_san": san,
        "best_frames": best_frames,
        "alt_frames": cont_frames,
        "eval_best": best_line["score"],
        "eval_alt": played_line["score"],
        "delta_cp": delta(best_line, played_line),
    }


class ChessCoachSession:
    """Thread-safe game state + dual Stockfish 19 engines (opponent + full-strength coach)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.engine_lock = threading.RLock()
        self.opp_lock = threading.Lock()
        self.generation = 0
        self.coach_lock = threading.Lock()
        sf = str(engine_path())
        self.coach_engine = chess.engine.SimpleEngine.popen_uci(sf, timeout=60)
        self.coach_engine.configure(OPTIONS)
        self.opp_engine = chess.engine.SimpleEngine.popen_uci(sf, timeout=60)
        self.opp_engine.configure(OPTIONS)
        self.engine_name = self.coach_engine.id.get("name", "Stockfish")

        self.board = chess.Board()
        self.human_color = chess.WHITE
        self.level = "club"
        self.model = self._default_model()
        self.history: list[dict] = []  # Per-ply history including pre-move FEN & eval snapshot
        self.last_eval = {"label": "0.00", "white_pct": 50.0, "score_white": {"cp": 0}}
        self.pgn_manager = PgnReviewManager()
        self._configure_opponent(self.level)

    def _default_model(self) -> str:
        models = self.installed_models()
        if DEFAULT_MODEL in models:
            return DEFAULT_MODEL
        return models[0] if models else DEFAULT_MODEL

    def installed_models(self) -> list[str]:
        try:
            tags = ollama_local("tags").get("models", [])
            names = [m["name"] for m in tags]
            # Prefer chess-coach models first, then qwen3.5
            names.sort(key=lambda n: (0 if "chess-coach" in n else (1 if "qwen3.5" in n else 2), n))
            return names
        except Exception:
            return [DEFAULT_MODEL]

    def _configure_opponent(self, level_key: str) -> None:
        cfg = LEVELS.get(level_key, LEVELS["club"])
        self.level = level_key if level_key in LEVELS else "club"
        if cfg["limit_strength"]:
            self.opp_engine.configure({"UCI_LimitStrength": True, "UCI_Elo": cfg["elo"]})
        else:
            self.opp_engine.configure({"UCI_LimitStrength": False, "Skill Level": cfg["skill"]})

    def _eval_board_white(self, b: chess.Board, nodes: int = 40000) -> dict:
        if b.is_game_over():
            out = b.outcome()
            if out and out.winner is chess.WHITE:
                return {"label": "1-0", "white_pct": 100.0, "score_white": {"mate": 0}}
            if out and out.winner is chess.BLACK:
                return {"label": "0-1", "white_pct": 0.0, "score_white": {"mate": 0}}
            return {"label": "½-½", "white_pct": 50.0, "score_white": {"cp": 0}}
        info = self.coach_engine.analyse(b, chess.engine.Limit(nodes=nodes), game=object())
        sc = info["score"].pov(chess.WHITE)
        packed = {"mate": sc.mate()} if sc.is_mate() else {"cp": sc.score()}
        return score_display(packed, pov_white=True)

    def _game_status(self) -> dict:
        b = self.board
        if not b.is_game_over():
            return {"over": False, "result": "*", "reason": ""}
        out = b.outcome()
        return {
            "over": True,
            "result": out.result() if out else "*",
            "reason": out.termination.name.replace("_", " ").title() if out else "Game Over",
        }

    def _legal_moves_map(self) -> dict[str, list[dict]]:
        moves: dict[str, list[dict]] = {}
        for m in self.board.legal_moves:
            src = chess.square_name(m.from_square)
            moves.setdefault(src, []).append(
                {
                    "to": chess.square_name(m.to_square),
                    "uci": m.uci(),
                    "promotion": chess.piece_symbol(m.promotion) if m.promotion else None,
                    "capture": self.board.is_capture(m),
                }
            )
        return moves

    def _export_pgn(self) -> str:
        game = chess.pgn.Game()
        game.headers["Event"] = "Local Chess Coach Game"
        game.headers["White"] = "You" if self.human_color == chess.WHITE else f"Stockfish ({LEVELS[self.level]['label']})"
        game.headers["Black"] = f"Stockfish ({LEVELS[self.level]['label']})" if self.human_color == chess.WHITE else "You"
        game.headers["Result"] = self._game_status()["result"]
        node = game
        for m in self.board.move_stack:
            node = node.add_variation(m)
        return str(game)

    def state(self) -> dict:
        last_move = None
        if self.board.move_stack:
            m = self.board.peek()
            last_move = {"from": chess.square_name(m.from_square), "to": chess.square_name(m.to_square)}
        king_in_check = (
            chess.square_name(self.board.king(self.board.turn))
            if self.board.is_check() and self.board.king(self.board.turn) is not None
            else None
        )
        return {
            "generation": self.generation, "context": narrative(self.board),
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "human_color": "white" if self.human_color == chess.WHITE else "black",
            "level": self.level,
            "model": self.model,
            "last_move": last_move,
            "check_square": king_in_check,
            "legal_moves": self._legal_moves_map(),
            "eval": self.last_eval,
            "status": self._game_status(),
            "history": [
                {
                    "ply": h["ply"],
                    "move_no": h["move_no"],
                    "side": h["side"],
                    "by": h["by"],
                    "san": h["san"],
                    "uci": h["uci"],
                    "fen_after": h["fen_after"],
                    "from": h["from"],
                    "to": h["to"],
                    "grade": h.get("grade"),
                    "best_san": h.get("best_san"),
                    "eval_after": h.get("eval_after"),
                    "coach": h.get("coach"),
                }
                for h in self.history
            ],
            "pgn": self._export_pgn(),
        }

    def _compute_stockfish_reply(self, board_copy: chess.Board, level_key: str) -> dict | None:
        """Compute Stockfish opponent reply on a board snapshot without holding self.lock."""
        if board_copy.is_game_over():
            return None
        cfg = LEVELS[level_key]
        limit = chess.engine.Limit(**cfg["limit"])
        pre_fen = board_copy.fen()
        side = "white" if board_copy.turn == chess.WHITE else "black"
        move_no = board_copy.fullmove_number
        with self.opp_lock:
            res = self.opp_engine.play(board_copy, limit, info=chess.engine.INFO_SCORE)
        move = res.move
        san = board_copy.san(move)
        board_copy.push(move)
        if board_copy.is_game_over():
            ev_after = self._eval_board_white(board_copy, nodes=15000)
        elif res.info and "score" in res.info:
            sc = res.info["score"].pov(chess.WHITE)
            packed = {"mate": sc.mate()} if sc.is_mate() else {"cp": sc.score()}
            ev_after = score_display(packed, pov_white=True)
        else:
            with self.engine_lock:
                ev_after = self._eval_board_white(board_copy, nodes=15000)
        return {
            "move_no": move_no,
            "side": side,
            "by": "stockfish",
            "san": san,
            "uci": move.uci(),
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
            "fen_before": pre_fen,
            "fen_after": board_copy.fen(),
            "eval_after": ev_after,
            "_move": move,
        }

    def _play_stockfish_reply(self) -> dict | None:
        computed = self._compute_stockfish_reply(self.board.copy(), self.level)
        if computed is None:
            return None
        move = computed.pop("_move")
        self.board.push(move)
        self.last_eval = computed["eval_after"]
        computed["ply"] = len(self.history) + 1
        self.history.append(computed)
        return computed

    def new_game(self, color: str = "white", level: str = "club", model: str | None = None) -> dict:
        with self.lock, self.engine_lock:
            self.generation += 1
            self.board = chess.Board()
            self.history = []
            self.human_color = chess.WHITE if color != "black" else chess.BLACK
            with self.opp_lock:
                self._configure_opponent(level)
            if model:
                self.model = model
            self.last_eval = {"label": "0.00", "white_pct": 50.0, "score_white": {"cp": 0}}
            if self.human_color == chess.BLACK:
                self._play_stockfish_reply()
            return self.state()

    def play_human_move(self, from_sq: str, to_sq: str, promotion: str | None = None) -> dict:
        with self.lock:
            if self.board.is_game_over():
                raise ValueError("Game is already over.")
            if self.board.turn != self.human_color:
                raise ValueError("It is not your turn.")
            uci = from_sq + to_sq + (promotion.lower() if promotion else "")
            move = self.board.parse_uci(uci)
            if move not in self.board.legal_moves:
                raise ValueError(f"Illegal move: {uci}")

            gen = self.generation
            level_key = self.level
            pre_board = self.board.copy()
            pre_fen = pre_board.fen()
            mover_turn = pre_board.turn
            side = "white" if mover_turn == chess.WHITE else "black"
            move_no = pre_board.fullmove_number
            san = pre_board.san(move)
            post_human = pre_board.copy()
            post_human.push(move)
            post_human_fen = post_human.fen()

        # Run Stockfish opponent reply AND fast human move grading in parallel (~2-3x lower latency)
        opp_box: dict[str, Any] = {"reply": None, "err": None}

        def run_opp() -> None:
            try:
                opp_box["reply"] = self._compute_stockfish_reply(post_human.copy(), level_key)
            except Exception as exc:
                opp_box["err"] = exc

        opp_thread = threading.Thread(target=run_opp, daemon=True)
        opp_thread.start()

        with self.engine_lock:
            best_info = search(self.coach_engine, pre_board, 18000, 1, None)[0]
            best_packed = pack(best_info, pre_board, mover_turn)
            best_uci = best_packed["pv"][0]
            best_san = pre_board.san(pre_board.parse_uci(best_uci))
            same_move = best_uci == move.uci()
            if same_move:
                played_packed = best_packed
            else:
                played_info = search(self.coach_engine, pre_board, 18000, 1, move)[0]
                played_packed = pack(played_info, pre_board, mover_turn)

        opp_thread.join()
        if opp_box["err"] is not None:
            raise opp_box["err"]

        grade = classify_move(best_packed["score"], played_packed["score"], same_move)
        ev_after_human = score_display(played_packed["score"], pov_white=(mover_turn == chess.WHITE))

        with self.lock:
            if self.generation != gen or self.board.fen() != pre_fen:
                raise ValueError("Board changed during move.")
            self.board.push(move)
            self.last_eval = ev_after_human
            human_entry = {
                "ply": len(self.history) + 1,
                "move_no": move_no,
                "side": side,
                "by": "human",
                "san": san,
                "uci": move.uci(),
                "from": from_sq,
                "to": to_sq,
                "fen_before": pre_fen,
                "fen_after": post_human_fen,
                "best_san": best_san,
                "best_packed": best_packed,
                "played_packed": played_packed,
                "grade": grade,
                "eval_after": ev_after_human,
                "coach": None,
            }
            self.history.append(human_entry)
            human_ply = human_entry["ply"]

            sf_reply = opp_box["reply"]
            if sf_reply is not None:
                sf_move = sf_reply.pop("_move")
                self.board.push(sf_move)
                self.last_eval = sf_reply["eval_after"]
                sf_reply["ply"] = len(self.history) + 1
                self.history.append(sf_reply)

            st = self.state()
            st["human_ply"] = human_ply
            st["human_fen_after"] = post_human_fen
            return st

    def undo(self) -> dict:
        with self.lock:
            if not any(h["by"] == "human" for h in self.history):
                return self.state()
            self.generation += 1
            # Undo back to the human's turn
            while self.history:
                last = self.history.pop()
                self.board.pop()
                if last["by"] == "human":
                    break
            if self.history:
                self.last_eval = self.history[-1]["eval_after"]
            else:
                self.last_eval = {"label": "0.00", "white_pct": 50.0, "score_white": {"cp": 0}}
            return self.state()

    def coach_ply(self, ply: int, model: str | None = None, force_tactical: bool = False, generation=None, style: str = "auto") -> dict:
        with self.lock:
            if generation is not None and generation != self.generation:
                raise ValueError("Expired coaching request")
            generation = self.generation
            entry = next((h for h in self.history if h["ply"] == ply), None)
            if entry is None:
                raise ValueError(f"Unknown ply: {ply}")
            use_model = model or self.model
            self.model = use_model
            fen_before = entry["fen_before"]
            board_before = self.board.copy() if hasattr(self,"board") else chess.Board(fen_before)
            while len(board_before.move_stack) > ply-1 and board_before.move_stack:
                board_before.pop()
            if board_before.fen() != fen_before:
                board_before = chess.Board(fen_before)
            uci = entry["uci"]
            grade = entry.get("grade") or {"code": "good", "label": "Move", "loss_cp": 0, "needs_tactical_coach": False}
            best_packed = entry.get("best_packed")
            played_packed = entry.get("played_packed")


        move = board_before.parse_uci(uci)
        use_style = style if style in STRATEGIC_MODES else "auto"

        # Serialize coach engine + Ollama calls so clicks don't collide
        with self.coach_lock:
            alt_packed = None
            with self.engine_lock:
                if best_packed is None or played_packed is None:
                    best_info = search(self.coach_engine, board_before, 70000, 1, None)[0]
                    best_packed = pack(best_info, board_before, board_before.turn)
                    if best_packed["pv"][0] == move.uci():
                        played_packed = best_packed
                    else:
                        played_info = search(self.coach_engine, board_before, 70000, 1, move)[0]
                        played_packed = pack(played_info, board_before, board_before.turn)
                    grade = classify_move(best_packed["score"], played_packed["score"], best_packed["pv"][0] == move.uci())

                if use_style == "analyst":
                    k = min(2, board_before.legal_moves.count())
                    top2 = search(self.coach_engine, board_before, 70000, k, None)
                    if len(top2) >= 2:
                        best_packed = pack(top2[0], board_before, board_before.turn)
                        alt_packed = pack(top2[1], board_before, board_before.turn)

                use_tactical = (use_style == "auto") and (force_tactical or grade.get("needs_tactical_coach", False) or grade["code"] == "uncertain")
                mate = immediate_mate(board_before, move)
                warning = opening_warning(board_before, move)
                compare = use_tactical and not mate and best_packed["pv"][0] != move.uci()
                if compare:
                    rec = build_coaching_record(self.coach_engine, board_before, played_move=move)

            if use_style in ("commentator", "coach", "teacher", "analyst"):
                s_out = coach_strategic(
                    use_style, board_before, use_model, move=move,
                    best_packed=best_packed, played_packed=played_packed, alt_packed=alt_packed,
                )
                best_frames = line_frames(board_before.fen(), best_packed["pv"], max_plies=5)
                cont_frames = line_frames(board_before.fen(), played_packed["pv"], max_plies=5)
                s_out.update(
                    best_san=best_frames[1]["san"] if len(best_frames) > 1 else board_before.san(move),
                    alt_san=board_before.san(move),
                    best_frames=best_frames,
                    alt_frames=cont_frames,
                    eval_best=best_packed["score"],
                    eval_alt=played_packed["score"],
                    delta_cp=delta(best_packed, played_packed),
                )
                coach_out = s_out
            elif mate:
                after = board_before.copy()
                after.push(move)
                reply = after.san(mate)
                played = dict(played_packed, pv=[move.uci(), mate.uci()])
                coach_out = coach_live_move(board_before, move, best_packed, played, grade, use_model)
                grade = dict(code="blunder", label="Allows mate", loss_cp=None, needs_tactical_coach=True)
                coach_out.update(pattern="Mate in one", text=(
                    f"After {board_before.san(move)}, {reply} is checkmate. "
                    "The king cannot escape, the checking piece cannot be taken and the check cannot be blocked."))
                if immediate_mate(board_before, board_before.parse_uci(best_packed["pv"][0])) is None:
                    coach_out["text"] += f" {coach_out['best_san']} avoids immediate mate."
                else:
                    coach_out.update(best_frames=[], best_san="", eval_best=None, eval_alt=None, delta_cp=None)
            elif compare and not rec["issues"] and not warning:
                coach_out = coach_tactical(rec, use_model)
            elif compare and rec["issues"]:
                grade = dict(code="uncertain", label="Uncertain", loss_cp=None, needs_tactical_coach=False)
                coach_out = coach_live_move(board_before, move, best_packed, played_packed, grade, use_model)
                coach_out.update(best_frames=[], best_san="", eval_best=None, eval_alt=None, delta_cp=None)
                coach_out["text"] += " The searches disagree, so the move grade is uncertain."
            else:
                coach_out = coach_live_move(board_before, move, best_packed, played_packed, grade, use_model)

            if warning and not mate and use_style == "auto":
                coach_out.update(pattern="King safety", text=warning + " " + coach_out["text"])

        with self.lock:
            if generation != self.generation:
                raise ValueError("Position changed during coaching")
            for h in self.history:
                if h is entry:
                    h["coach"] = coach_out
                    h["grade"] = grade
                    h["best_san"] = coach_out["best_san"] if coach_out.get("eval_best") else None
                    break
        return {"generation": generation, "ply": ply, "grade": grade, "coach": coach_out}

    def coach_current_hint(self, model: str | None = None, style: str = "auto") -> dict:
        with self.lock:
            if self.board.is_game_over():
                raise ValueError("Game is already over.")
            generation = self.generation
            cur_fen = self.board.fen()
            use_model = model or self.model
            self.model = use_model
            board = self.board.copy()
        with self.coach_lock:
            if style == "hint":
                with self.engine_lock:
                    best_info = search(self.coach_engine, board, 70000, 1, None)[0]
                    best_packed = pack(best_info, board, board.turn)
                coach_out = coach_strategic("hint", board, use_model, best_packed=best_packed)
                coach_out.update(best_san="", alt_san="", best_frames=[], alt_frames=[], eval_best=None, eval_alt=None, delta_cp=None)
            elif style == "analyst":
                with self.engine_lock:
                    k = min(2, board.legal_moves.count())
                    top2 = search(self.coach_engine, board, 70000, k, None)
                    best_packed = pack(top2[0], board, board.turn)
                    alt_packed = pack(top2[1], board, board.turn) if len(top2) >= 2 else None
                coach_out = coach_strategic("analyst", board, use_model, best_packed=best_packed, alt_packed=alt_packed)
                best_frames = line_frames(board.fen(), best_packed["pv"], max_plies=5)
                alt_frames = line_frames(board.fen(), alt_packed["pv"], max_plies=5) if alt_packed else []
                coach_out.update(
                    best_san=best_frames[1]["san"] if len(best_frames) > 1 else "",
                    alt_san=alt_frames[1]["san"] if len(alt_frames) > 1 else "",
                    best_frames=best_frames, alt_frames=alt_frames,
                    eval_best=best_packed["score"], eval_alt=alt_packed["score"] if alt_packed else None,
                    delta_cp=delta(best_packed, alt_packed) if alt_packed else None,
                )
            else:
                with self.engine_lock:
                    rec = build_coaching_record(self.coach_engine, board, played_move=None)
                coach_out = coach_tactical(rec, use_model)
        with self.lock:
            if generation != self.generation or self.board.fen() != cur_fen:
                raise ValueError("Position changed during hint")
        return {"generation": generation, "fen": cur_fen, "coach": coach_out}

    def close(self) -> None:
        for eng in (self.coach_engine, self.opp_engine):
            try:
                eng.quit()
            except Exception:
                pass


def make_handler(session: ChessCoachSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # Keep terminal output clean

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: dict) -> None:
            self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _read_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if not length:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _send_attachment(self, body: bytes, content_type: str, filename: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, UI_FILE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                with session.lock:
                    st = session.state()
                self._json(
                    HTTPStatus.OK,
                    {
                        "engine": session.engine_name,
                        "models": session.installed_models(),
                        "styles": ["auto", *STRATEGIC_MODES],
                        "levels": {k: v["label"] for k, v in LEVELS.items()},
                        "state": st,
                    },
                )
            elif path == "/api/pgn/sample":
                if SAMPLE_PGN_FILE.exists():
                    self._json(HTTPStatus.OK, {"pgn": SAMPLE_PGN_FILE.read_text(encoding="utf-8"), "name": SAMPLE_PGN_FILE.name})
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "Sample PGN not found"})
            elif path == "/api/pgn/status":
                job_id = (qs.get("job_id") or [""])[0]
                try:
                    self._json(HTTPStatus.OK, session.pgn_manager.status(job_id))
                except Exception as exc:
                    self._json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            elif path == "/api/pgn/download":
                job_id = (qs.get("job_id") or [""])[0]
                fmt = (qs.get("format") or ["md"])[0].lower()
                try:
                    if fmt == "pgn":
                        content = session.pgn_manager.export_annotated_pgn(job_id)
                        self._send_attachment(content.encode("utf-8"), "application/x-chess-pgn; charset=utf-8", f"chess_coach_{job_id}.pgn")
                    else:
                        content = session.pgn_manager.export_markdown(job_id)
                        self._send_attachment(content.encode("utf-8"), "text/markdown; charset=utf-8", f"chess_coach_{job_id}.md")
                except Exception as exc:
                    self._json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_body()
                path = urllib.parse.urlparse(self.path).path
                if path == "/api/new":
                    st = session.new_game(
                        color=body.get("color", "white"),
                        level=body.get("level", "club"),
                        model=body.get("model"),
                    )
                    self._json(HTTPStatus.OK, st)
                elif path == "/api/move":
                    st = session.play_human_move(
                        body["from"], body["to"], body.get("promotion")
                    )
                    self._json(HTTPStatus.OK, st)
                elif path == "/api/undo":
                    self._json(HTTPStatus.OK, session.undo())
                elif path == "/api/coach":
                    out = session.coach_ply(
                        int(body["ply"]),
                        model=body.get("model"),
                        generation=body.get("generation"),
                        force_tactical=bool(body.get("force_tactical", False)),
                        style=body.get("style", "auto"),
                    )
                    self._json(HTTPStatus.OK, out)
                elif path == "/api/hint":
                    out = session.coach_current_hint(
                        model=body.get("model"),
                        style=body.get("style", "auto"),
                    )
                    self._json(HTTPStatus.OK, out)
                elif path == "/api/pgn/start":
                    models = session.installed_models()
                    default_v2 = "chess-coach-qwen35:v2" if "chess-coach-qwen35:v2" in models else session.model
                    out = session.pgn_manager.start(
                        pgn_text=body.get("pgn", ""),
                        model=body.get("model") or default_v2,
                        preset=body.get("preset", "broadcast"),
                        engine=session.coach_engine,
                        engine_lock=session.engine_lock,
                        coach_lock=session.coach_lock,
                        nodes=int(body.get("nodes", 60000)),
                    )
                    self._json(HTTPStatus.OK, out)
                elif path == "/api/pgn/cancel":
                    out = session.pgn_manager.cancel(body.get("job_id", ""))
                    self._json(HTTPStatus.OK, out)
                elif path == "/api/pgn/perspective":
                    out = session.pgn_manager.get_or_compute_perspective(
                        job_id=body.get("job_id", ""),
                        ply=int(body["ply"]),
                        style=body.get("style", "commentator"),
                        model=body.get("model"),
                        engine=session.coach_engine,
                        engine_lock=session.engine_lock,
                        coach_lock=session.coach_lock,
                    )
                    self._json(HTTPStatus.OK, out)
                elif path == "/api/fen/analyze":
                    models = session.installed_models()
                    default_v2 = "chess-coach-qwen35:v2" if "chess-coach-qwen35:v2" in models else session.model
                    out = analyze_fen_position(
                        fen=body.get("fen", ""),
                        model=body.get("model") or default_v2,
                        engine=session.coach_engine,
                        engine_lock=session.engine_lock,
                        coach_lock=session.coach_lock,
                        nodes=int(body.get("nodes", 100000)),
                        include_hint=bool(body.get("include_hint", True)),
                    )
                    self._json(HTTPStatus.OK, out)
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="Run local Chess Coach web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    session = ChessCoachSession()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    print(f"Chess Coach Web App running at http://{args.host}:{args.port}", flush=True)
    print(f"Engine: {session.engine_name} | Default coach model: {session.model}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        session.close()


if __name__ == "__main__":
    main()
