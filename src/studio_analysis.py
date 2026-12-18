"""PGN complete-game live commentary manager and FEN deep position analyzer.

Powers the PGN Game Review and FEN Position Analyzer tabs in Chess Coach Studio,
reusing Stockfish 19, python-chess, src.strategic, and src.strategic_live.
"""

import io
import threading
import time
import uuid
from typing import Any

import chess
import chess.engine
import chess.pgn

from .iterations import search
from .strategic import structure
import copy
from .pgn_input import parse
from .openings import narrative
from .strategic_live import STRATEGIC_MODES, coach_strategic
from .test_stockfish import delta, pack

VALID_PRESETS = ("broadcast", "full", "commentator", "coach", "teacher", "analyst")


def score_to_cp(score: dict | None) -> int:
    if not score:
        return 0
    if "mate" in score:
        return 10000 if score["mate"] > 0 else -10000
    return int(score.get("cp", 0))


def score_display(score: dict, pov_white: bool = True) -> dict:
    """Display label + White eval-bar percentage (0..100)."""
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
    clamped = max(-900, min(900, cp))
    pct = 50.0 + (clamped / 900.0) * 46.0
    return {"label": label, "white_pct": round(pct, 1), "score_white": s}


def classify_move(best_score: dict, played_score: dict, same_move: bool) -> dict:
    if same_move:
        return {"code": "best", "label": "Best Move", "loss_cp": 0}
    best_cp = score_to_cp(best_score)
    played_cp = score_to_cp(played_score)
    loss = max(0, best_cp - played_cp)
    missed_mate = ("mate" in best_score and best_score["mate"] > 0) and not (
        "mate" in played_score and played_score["mate"] > 0
    )
    allowed_mate = ("mate" in played_score and played_score["mate"] < 0) and not (
        "mate" in best_score and best_score["mate"] < 0
    )
    if missed_mate or allowed_mate or loss >= 220:
        return {"code": "blunder", "label": "Blunder", "loss_cp": loss}
    if loss >= 110:
        return {"code": "mistake", "label": "Mistake", "loss_cp": loss}
    if loss >= 55:
        return {"code": "inaccuracy", "label": "Inaccuracy", "loss_cp": loss}
    if loss >= 20:
        return {"code": "good", "label": "Good", "loss_cp": loss}
    return {"code": "excellent", "label": "Excellent", "loss_cp": loss}


def line_frames(start_fen: str, pv_uci: list[str], max_plies: int = 6) -> list[dict]:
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


def parse_pgn_text(pgn_text: str) -> dict:
    """Parse PGN text and extract all legal mainline plies with pre/post FENs."""
    text = (pgn_text or "").strip()
    if not text:
        raise ValueError("PGN text is empty.")
    game = parse(text)
    board = game.board()
    initial_fen = board.fen()
    moves_meta: list[dict[str, Any]] = []
    for ply, node in enumerate(game.mainline(), start=1):
        move = node.move
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move in PGN at ply {ply}: {move}")
        pre_fen = board.fen()
        side = "white" if board.turn else "black"
        move_no = board.fullmove_number
        san = board.san(move)
        board.push(move)
        moves_meta.append(
            {
                "context": narrative(board), "annotation": node.comment, "nags": sorted(node.nags),
                "ply": ply,
                "move_no": move_no,
                "side": side,
                "move_label": f"{move_no}. {san}" if side == "white" else f"{move_no}... {san}",
                "san": san,
                "uci": move.uci(),
                "from": chess.square_name(move.from_square),
                "to": chess.square_name(move.to_square),
                "fen_before": pre_fen,
                "fen_after": board.fen(),
                "analyzed": False,
                "grade": None,
                "eval_after": {"label": "0.00", "white_pct": 50.0, "score_white": {"cp": 0}},
                "best_san": None,
                "best_frames": [],
                "played_frames": [],
                "notes": {},
                "_packed": None,
            }
        )
    if not moves_meta:
        raise ValueError("PGN contains no moves.")
    if len(moves_meta) > 300:
        raise ValueError("PGN exceeds 300 plies limit (150 full moves).")
    return {
        "headers": dict(game.headers),
        "_original": game, "initial_fen": initial_fen,
        "moves": moves_meta,
    }


def _public_move(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


class PgnReviewManager:
    """Thread-safe background PGN commentary runner with live progress and exports."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}

    def start(
        self,
        pgn_text: str,
        model: str,
        preset: str,
        engine: chess.engine.SimpleEngine,
        engine_lock: threading.RLock,
        coach_lock: threading.Lock,
        nodes: int = 60000,
        call_model: bool = True,
    ) -> dict:
        if preset not in VALID_PRESETS:
            preset = "broadcast"
        parsed = parse_pgn_text(pgn_text)
        job_id = uuid.uuid4().hex[:10]
        job: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "cancelled": False,
            "error": None,
            "model": model,
            "preset": preset,
            "nodes": nodes,
            "headers": parsed["headers"],
            "_original": parsed["_original"], "initial_fen": parsed["initial_fen"],
            "total_plies": len(parsed["moves"]),
            "done_plies": 0,
            "current_move": parsed["moves"][0]["move_label"],
            "started_at": time.time(),
            "finished_at": None,
            "moves": parsed["moves"],
        }
        with self.lock:
            # Cancel any previous running job so Ollama/Stockfish stays snappy
            for prev in self.jobs.values():
                if prev["status"] == "running":
                    prev["cancelled"] = True
            self.jobs[job_id] = job
            # Keep last 6 jobs in memory
            if len(self.jobs) > 6:
                oldest = sorted(self.jobs.keys(), key=lambda k: self.jobs[k]["started_at"])[:-6]
                for k in oldest:
                    self.jobs.pop(k, None)

        t = threading.Thread(
            target=self._worker,
            args=(job, engine, engine_lock, coach_lock, call_model),
            daemon=True,
        )
        t.start()
        return self.status(job_id)

    def _worker(
        self,
        job: dict[str, Any],
        engine: chess.engine.SimpleEngine,
        engine_lock: threading.RLock,
        coach_lock: threading.Lock,
        call_model: bool,
    ) -> None:
        try:
            board = chess.Board(job["initial_fen"])
            for m in job["moves"]:
                if job["cancelled"]:
                    with self.lock:
                        job["status"] = "cancelled"
                        job["finished_at"] = time.time()
                    return
                with self.lock:
                    job["current_move"] = m["move_label"]


                move = board.parse_uci(m["uci"])
                need_alt = job["preset"] in ("full", "analyst")

                with coach_lock:
                    with engine_lock:
                        k = min(2, board.legal_moves.count()) if need_alt else 1
                        ranked = search(engine, board, job["nodes"], k, None)
                        best_packed = pack(ranked[0], board, board.turn)
                        alt_packed = pack(ranked[1], board, board.turn) if len(ranked) >= 2 else None
                        if best_packed["pv"][0] == move.uci():
                            played_packed = best_packed
                        else:
                            played_info = search(engine, board, job["nodes"], 1, move)[0]
                            played_packed = pack(played_info, board, board.turn)

                    grade = classify_move(
                        best_packed["score"],
                        played_packed["score"],
                        best_packed["pv"][0] == move.uci(),
                    )
                    eval_after = score_display(played_packed["score"], pov_white=board.turn)
                    best_san = board.san(board.parse_uci(best_packed["pv"][0]))
                    best_frames = line_frames(m["fen_before"], best_packed["pv"], max_plies=5)
                    played_frames = line_frames(m["fen_before"], played_packed["pv"], max_plies=5)

                    if job["preset"] == "broadcast":
                        styles = ["coach"] if grade["loss_cp"] >= 45 else ["commentator"]
                    elif job["preset"] == "full":
                        styles = ["commentator", "coach", "analyst"]
                    else:
                        styles = [job["preset"]]

                    notes: dict[str, Any] = {}
                    for st in styles:
                        if job["cancelled"]:
                            break
                        notes[st] = coach_strategic(
                            st,
                            board,
                            job["model"],
                            move=move,
                            best_packed=best_packed,
                            played_packed=played_packed,
                            alt_packed=alt_packed,
                            call_model=call_model,
                        )

                with self.lock:
                    if job["cancelled"]: break
                    m["grade"] = grade
                    m["eval_after"] = eval_after
                    m["best_san"] = best_san
                    m["best_frames"] = best_frames
                    m["played_frames"] = played_frames
                    for style, note in notes.items():
                        m["notes"].setdefault(style, note)
                    m["_packed"] = {"best": best_packed, "played": played_packed, "alt": alt_packed}
                    m["analyzed"] = True
                    job["done_plies"] += 1
                board.push(move)

            with self.lock:
                job["status"] = "cancelled" if job["cancelled"] else "done"
                job["current_move"] = ""
                job["finished_at"] = time.time()
        except Exception as exc:
            with self.lock:
                job["status"] = "error"
                job["error"] = str(exc)
                job["finished_at"] = time.time()

    def status(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown PGN job: {job_id}")
            total = max(1, job["total_plies"])
            done = job["done_plies"]
            elapsed = round((job["finished_at"] or time.time()) - job["started_at"], 1)
            return {
                "job_id": job["job_id"],
                "status": job["status"],
                "error": job["error"],
                "model": job["model"],
                "preset": job["preset"],
                "headers": job["headers"],
                "initial_fen": job["initial_fen"],
                "done_plies": done,
                "total_plies": job["total_plies"],
                "pct": round(100.0 * done / total, 1),
                "current_move": job["current_move"],
                "elapsed_s": elapsed,
                "moves": [_public_move(m) for m in job["moves"]],
            }

    def cancel(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown PGN job: {job_id}")
            job["cancelled"] = True
            if job["status"] == "running":
                job["status"] = "cancelled"
        return self.status(job_id)

    def get_or_compute_perspective(
        self,
        job_id: str,
        ply: int,
        style: str,
        model: str | None,
        engine: chess.engine.SimpleEngine,
        engine_lock: threading.RLock,
        coach_lock: threading.Lock,
        call_model: bool = True,
    ) -> dict:
        if style not in ("commentator", "coach", "teacher", "analyst"):
            raise ValueError(f"Unsupported perspective: {style}")
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown PGN job: {job_id}")
            m = next((x for x in job["moves"] if x["ply"] == ply), None)
            if m is None:
                raise ValueError(f"Unknown ply: {ply}")
            use_model = model or job["model"]
            existing = m["notes"].get(style)
            if job["cancelled"]:
                raise ValueError("Review cancelled")
            history = [x["uci"] for x in job["moves"][:ply-1]]
            key = (use_model, job["nodes"], style, "history-v3", call_model)
            if not call_model and existing and m.get("_keys", {}).get(style) == key:
                return {"ply": ply, "style": style, "note": existing, "move": _public_move(m)}
            fen_before = m["fen_before"]
            uci = m["uci"]
            packed = m.get("_packed")
            nodes = job["nodes"]

        board = chess.Board(job["initial_fen"])
        for u in history:
            board.push_uci(u)
        assert board.fen() == fen_before
        move = board.parse_uci(uci)

        with coach_lock:
            best_packed = packed["best"] if packed else None
            played_packed = packed["played"] if packed else None
            alt_packed = packed["alt"] if packed else None
            if best_packed is None or played_packed is None or (style == "analyst" and alt_packed is None):
                with engine_lock:
                    k = min(2, board.legal_moves.count())
                    ranked = search(engine, board, nodes, k, None)
                    best_packed = pack(ranked[0], board, board.turn)
                    alt_packed = pack(ranked[1], board, board.turn) if len(ranked) >= 2 else None
                    if best_packed["pv"][0] == move.uci():
                        played_packed = best_packed
                    else:
                        played_info = search(engine, board, nodes, 1, move)[0]
                        played_packed = pack(played_info, board, board.turn)

            note = coach_strategic(
                style,
                board,
                use_model,
                move=move,
                best_packed=best_packed,
                played_packed=played_packed,
                alt_packed=alt_packed,
                call_model=call_model,
            )

        with self.lock:
            if job["cancelled"]: raise ValueError("Review cancelled")
            m.setdefault("_keys", {})[style] = key
            m["notes"][style] = note
            m["_packed"] = {"best": best_packed, "played": played_packed, "alt": alt_packed}
            if not m["analyzed"]:
                m["grade"] = classify_move(best_packed["score"], played_packed["score"], best_packed["pv"][0] == move.uci())
                m["eval_after"] = score_display(played_packed["score"], pov_white=board.turn)
                m["best_san"] = board.san(board.parse_uci(best_packed["pv"][0]))
                m["best_frames"] = line_frames(fen_before, best_packed["pv"], max_plies=5)
                m["played_frames"] = line_frames(fen_before, played_packed["pv"], max_plies=5)
            return {"ply": ply, "style": style, "note": note, "move": _public_move(m)}

    def export_markdown(self, job_id: str) -> str:
        st = self.status(job_id)
        h = st["headers"]
        title = f"{h.get('White', 'White')} vs. {h.get('Black', 'Black')}"
        event = h.get("Event", "PGN Game Review")
        result = h.get("Result", "*")
        lines = [
            f"# {title} — {event}",
            f"**Result:** `{result}` | **Model:** `{st['model']}` | **Preset:** `{st['preset']}` | **Analyzed:** `{st['done_plies']}/{st['total_plies']}` plies",
            "",
        ]
        for m in st["moves"]:
            ev = m["eval_after"]["label"] if m.get("eval_after") else "0.00"
            grade = m["grade"]["label"] if m.get("grade") else "Pending"
            best = f" *(Best: `{m['best_san']}`)*" if m.get("best_san") and m["best_san"] != m["san"] and m.get("grade") and m["grade"]["loss_cp"] >= 45 else ""
            lines.append(f"### `{m['move_label']}` — `{ev}` ({grade}){best}")
            notes = m.get("notes") or {}
            if not notes:
                lines.append("- *(Not yet commented)*")
            else:
                for role in ("commentator", "coach", "teacher", "analyst"):
                    if role in notes:
                        fb = " *(verified fallback)*" if notes[role].get("fallback") else ""
                        lines.append(f"- **{role.capitalize()}**{fb}: {notes[role]['text']}")
            lines.append("")
        return "\n".join(lines)

    def export_annotated_pgn(self, job_id: str) -> str:
        st = self.status(job_id)
        game = copy.deepcopy(self.jobs[job_id]["_original"])
        node: chess.pgn.GameNode = game
        for m in st["moves"]:
            node = node.variation(0)
            parts = []
            if m.get("eval_after"):
                parts.append(f"[{m['eval_after']['label']}]")
            if m.get("grade"):
                parts.append(f"({m['grade']['label']})")
            for role in ("commentator", "coach", "teacher", "analyst"):
                if role in (m.get("notes") or {}):
                    clean = m["notes"][role]["text"].replace("{", "(").replace("}", ")")
                    parts.append(f"{role.capitalize()}: {clean}")
            if parts:
                node.comment = " ".join(parts + [node.comment]).strip()
        exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
        return game.accept(exporter)


def analyze_fen_position(
    fen: str,
    model: str,
    engine: chess.engine.SimpleEngine,
    engine_lock: threading.RLock,
    coach_lock: threading.Lock,
    nodes: int = 100000,
    include_hint: bool = True,
    call_model: bool = True,
) -> dict:
    """Deep Stockfish 19 MultiPV + grounded strategic analysis for any legal FEN."""
    raw_fen = (fen or "").strip()
    if not raw_fen:
        raise ValueError("FEN string is empty.")
    try:
        board = chess.Board(raw_fen)
    except Exception as exc:
        raise ValueError(f"Invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise ValueError("Invalid chess position (check kings, pawns, or check legality).")
    if board.is_game_over():
        out = board.outcome()
        reason = out.termination.name.replace("_", " ").title() if out else "Game over"
        return {
            "context": narrative(board), "fen": board.fen(),
            "turn": "white" if board.turn else "black",
            "in_check": board.is_check(),
            "game_over": True,
            "reason": reason,
            "eval_white": {"label": out.result() if out else "*", "white_pct": 100.0 if (out and out.winner is chess.WHITE) else (0.0 if (out and out.winner is chess.BLACK) else 50.0)},
            "candidates": [],
            "notes": {},
            "structure": {"white": structure(board, chess.WHITE), "black": structure(board, chess.BLACK)},
            "export_md": f"# Position Analysis\n**FEN:** `{board.fen()}`\n\nGame is already over: **{reason}**.\n",
        }

    t0 = time.perf_counter()
    with coach_lock:
        with engine_lock:
            k = min(3, board.legal_moves.count())
            ranked = search(engine, board, nodes, k, None)
            packed_list = [pack(info, board, board.turn) for info in ranked]

        candidates = []
        for idx, pk in enumerate(packed_list, start=1):
            m = board.parse_uci(pk["pv"][0])
            ev_white = score_display(pk["score"], pov_white=board.turn)
            candidates.append(
                {
                    "rank": idx,
                    "san": board.san(m),
                    "uci": m.uci(),
                    "from": chess.square_name(m.from_square),
                    "to": chess.square_name(m.to_square),
                    "eval_white": ev_white,
                    "score_mover": pk["score"],
                    "frames": line_frames(board.fen(), pk["pv"], max_plies=6),
                }
            )

        best_pk = packed_list[0]
        alt_pk = packed_list[1] if len(packed_list) >= 2 else None
        best_move = board.parse_uci(best_pk["pv"][0])

        notes: dict[str, Any] = {}
        if include_hint:
            notes["hint"] = coach_strategic(
                "hint", board, model, best_packed=best_pk, call_model=call_model
            )
        if alt_pk is not None:
            notes["analyst"] = coach_strategic(
                "analyst", board, model, best_packed=best_pk, alt_packed=alt_pk, call_model=call_model
            )
        notes["coach"] = coach_strategic(
            "coach", board, model, move=best_move, hypothetical=True, best_packed=best_pk, played_packed=best_pk, call_model=call_model
        )
        notes["teacher"] = coach_strategic(
            "teacher", board, model, move=best_move, hypothetical=True, best_packed=best_pk, played_packed=best_pk, call_model=call_model
        )

    w_struct = structure(board, chess.WHITE)
    b_struct = structure(board, chess.BLACK)
    top_eval = candidates[0]["eval_white"]
    total_sec = round(time.perf_counter() - t0, 2)

    md_lines = [
        "# FEN Position Analysis",
        f"**FEN:** `{board.fen()}`",
        f"**Side to move:** {'White' if board.turn else 'Black'} | **Best Move:** `{candidates[0]['san']}` (`{top_eval['label']}`) | **Model:** `{model}`",
        "",
        "## Top Stockfish 19 Lines",
    ]
    for c in candidates:
        pv_str = " ".join(f["san"] for f in c["frames"][1:])
        md_lines.append(f"{c['rank']}. **`{c['san']}`** (`{c['eval_white']['label']}`): `{pv_str}`")
    md_lines.append("")
    md_lines.append("## Chess Coach Perspectives")
    for role in ("analyst", "coach", "teacher", "hint"):
        if role in notes:
            md_lines.append(f"- **{role.capitalize()}**: {notes[role]['text']}")

    return {
        "context": narrative(board), "fen": board.fen(),
        "turn": "white" if board.turn else "black",
        "in_check": board.is_check(),
        "game_over": False,
        "model": model,
        "seconds": total_sec,
        "eval_white": top_eval,
        "best_san": candidates[0]["san"],
        "candidates": candidates,
        "notes": notes,
        "structure": {"white": w_struct, "black": b_struct},
        "export_md": "\n".join(md_lines) + "\n",
    }
