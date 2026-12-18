"""Live strategic coaching for all 5 communication modes with deterministic verification.

Modes:
  - commentator : concise play-by-play commentary
  - coach       : actionable move assessment, recapture/plan prompts
  - teacher     : reusable chess principles grounded in board facts
  - analyst     : candidate move comparison with engine scores
  - hint        : non-leaking guidance (check-evasion or positional/tactical nudge)

Preserves the existing board-evidence-1 tactical JSON pipeline untouched while
enabling side-by-side use of chess-coach-qwen35:v2 and chess-coach-qwen35:v1.
"""

import json
import re
import time
from typing import Any

import chess

from .preflight import local as ollama_local
from .openings import after_move, narrative
from .claim_checks import screen
from .strategic import features, label, sq

STRATEGIC_MODES = ("commentator", "coach", "teacher", "analyst", "hint")

STRATEGIC_SYSTEM = (
    "You are a chess coach. Use only the supplied evidence. Describe the played move or "
    "compare the candidate moves. Distinguish possible replies from actual play. "
    "Give concise plain English with SAN, tailored to the requested mode."
)

HINT_CHECK_SYSTEM = (
    "Give a short defensive hint. Identify the checking piece and legal ways to respond "
    "without giving the answer move."
)

HINT_GENERAL_SYSTEM = (
    "Give a short coaching hint for the side to move using only the supplied board evidence. "
    "Point toward the active piece, target square, or key idea WITHOUT revealing the exact answer move in SAN."
)

ORDINAL_RANK = {
    1: "first", 2: "second", 3: "third", 4: "fourth",
    5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth",
}


def _side(color: bool) -> str:
    return "White" if color else "Black"


def _evasion_counts(board: chess.Board) -> dict[str, int]:
    """Count legal check evasions by category (king, capture, block)."""
    checkers = list(board.checkers())
    counts: dict[str, int] = {}
    if not checkers:
        return counts
    k_sq = board.king(board.turn)
    between = chess.between(k_sq, checkers[0]) if len(checkers) == 1 else chess.BB_EMPTY
    for m in board.legal_moves:
        if m.from_square == k_sq:
            counts["king"] = counts.get("king", 0) + 1
        elif len(checkers) == 1 and m.to_square == checkers[0]:
            counts["capture"] = counts.get("capture", 0) + 1
        elif len(checkers) == 1 and (chess.BB_SQUARES[m.to_square] & between):
            counts["block"] = counts.get("block", 0) + 1
    return counts


def _exact_line_kind(sq_a: int, sq_b: int) -> tuple[str, str]:
    """Return ('file', 'e-file'), ('rank', 'seventh rank'), ('diagonal', 'diagonal'), or ('none', '')."""
    fa, ra = chess.square_file(sq_a), chess.square_rank(sq_a)
    fb, rb = chess.square_file(sq_b), chess.square_rank(sq_b)
    if fa == fb:
        return "file", f"{chess.FILE_NAMES[fa]}-file"
    if ra == rb:
        return "rank", f"{ORDINAL_RANK[ra + 1]} rank"
    if abs(fa - fb) == abs(ra - rb):
        return "diagonal", "diagonal"
    return "none", ""


def _trim_feature(feat: dict) -> dict:
    """Match the compact strategic JSON evidence schema used in release_v2 & strategic_dev_100."""
    out = {
        "san": feat["san"],
        "piece": feat["piece"],
        "origin": feat["origin"],
        "destination": feat["destination"],
    }
    for key in ("capture", "check", "mate", "castle", "promotion", "en_passant"):
        if feat.get(key):
            out[key] = feat[key]
    for key in ("targets", "guards", "opened", "legal_captures_of_mover", "centre", "open_files"):
        if feat.get(key):
            out[key] = feat[key]
    out['central']=feat.get('central',[])
    out['open_files']=feat.get('after',{}).get('open_files',[])
    if feat.get("king_cover"):
        out["king_cover"] = feat["king_cover"]
    return out


def _score_cp(score: dict | None) -> int:
    if not score:
        return 0
    if "mate" in score:
        return 10000 if score["mate"] > 0 else -10000
    return int(score.get("cp", 0))


def _pv_san(board: chess.Board, pv_uci: list[str], limit: int = 2) -> list[str]:
    sim = board.copy()
    sans: list[str] = []
    for u in pv_uci[:limit]:
        try:
            m = sim.parse_uci(u)
            if m not in sim.legal_moves:
                break
            sans.append(sim.san(m))
            sim.push(m)
        except Exception:
            break
    return sans


def build_live_payload(
    mode: str,
    board_before: chess.Board,
    move: chess.Move | None = None,
    best_packed: dict | None = None,
    played_packed: dict | None = None,
    alt_packed: dict | None = None,
) -> tuple[str, dict]:
    """Build (system_prompt, user_payload_dict) grounded in python-chess & Stockfish."""
    if mode not in STRATEGIC_MODES:
        raise ValueError(f"Unknown strategic mode: {mode}")

    if mode == "hint":
        if board_before.is_check():
            checkers = [label(board_before, s) for s in board_before.checkers()]
            payload = {
                "mode": "hint",
                "side": _side(board_before.turn),
                "fen": board_before.fen(),
                "checking": checkers,
                "evasions": _evasion_counts(board_before),
            }
            return HINT_CHECK_SYSTEM, payload
        # Non-check positional/tactical hint (never passes best SAN to the model if we want zero leaks,
        # instead describes the best piece/square/idea safely)
        best_uci = (best_packed or {}).get("pv", [None])[0]
        best_move = board_before.parse_uci(best_uci) if best_uci else next(iter(board_before.legal_moves))
        feat = features(board_before, best_move)
        payload = {
            "mode": "hint",
            "side": _side(board_before.turn),
            "fen": board_before.fen(),
            "in_check": False,
            "focus_piece": f"{feat['piece']} on {feat['origin']}",
            "idea_targets": feat.get("targets", [])[:2],
            "idea_guards": feat.get("guards", [])[:2],
            "is_capture": bool(feat.get("capture")),
            "gives_check": bool(feat.get("check")),
            "is_castle": bool(feat.get("castle")),
            "_hidden_best_san": feat["san"],
        }
        return HINT_GENERAL_SYSTEM, payload

    if mode == "analyst":
        candidates: list[tuple[chess.Move, dict]] = []
        if best_packed and best_packed.get("pv"):
            m1 = board_before.parse_uci(best_packed["pv"][0])
            candidates.append((m1, best_packed))
        if alt_packed and alt_packed.get("pv"):
            m2 = board_before.parse_uci(alt_packed["pv"][0])
            if not candidates or m2 != candidates[0][0]:
                candidates.append((m2, alt_packed))
        elif move is not None and played_packed and played_packed.get("pv", [])[:1]==[move.uci()] and (not candidates or move != candidates[0][0]):
            candidates.append((move, played_packed))
        candidates=[(m,pk) for m,pk in candidates if pk.get("score") and not pk.get("bound") and not pk.get("incomplete")]
        opts = [_trim_feature(features(board_before, m)) for m, _ in candidates[:2]]
        score_map = {board_before.san(m): _score_cp(pk.get("score")) for m, pk in candidates[:2]}
        gap = abs(_score_cp(candidates[0][1].get("score")) - _score_cp(candidates[1][1].get("score"))) if len(candidates) >= 2 else 0
        payload = {
            "mode": "analyst",
            "side": _side(board_before.turn),
            "fen": board_before.fen(),
            "options": opts,
            "paired_scores_cp": [score_map],
            "within_30_at_both": None, "close_in_search": len(opts)==2 and gap<=30,
        }
        return STRATEGIC_SYSTEM, payload

    # Played-move modes: commentator, coach, teacher
    if move is None:
        raise ValueError(f"Mode '{mode}' requires a played move")
    feat = _trim_feature(features(board_before, move))
    payload: dict[str, Any] = {
        "mode": mode,
        "side": _side(board_before.turn),
        "fen": board_before.fen(),
        "played": feat,
    }
    if mode != "commentator" and played_packed and played_packed.get("score") and not played_packed.get("bound") and best_packed and best_packed.get("score") and not best_packed.get("bound") and best_packed.get("pv") and best_packed["pv"][0] != move.uci():
        gap = _score_cp(best_packed.get("score")) - _score_cp((played_packed or {}).get("score"))
        if gap >= 45:
            payload["stronger_line"] = _pv_san(board_before, best_packed["pv"], limit=2)
    elif played_packed and len(played_packed.get("pv", [])) >= 2 and not feat.get("mate"):
        reply_sans = _pv_san(board_before, played_packed["pv"], limit=2)
        if len(reply_sans) >= 2:
            payload["possible_reply"] = reply_sans[1]
    return STRATEGIC_SYSTEM, payload


def verify_strategic_output(mode: str, payload: dict, board_before: chess.Board, text: str) -> list[str]:
    """Deterministically check plain-English strategic output against python-chess facts."""
    errors: list[str] = []
    clean = (text or "").strip()
    if len(clean) < 12:
        return ["response too short"]
    low = clean.lower()

    if mode == "analyst" and len(payload["options"]) == 1:
        san = payload["options"][0]["san"]
        if (san in payload["paired_scores_cp"][0] and board_before.parse_san(san) in board_before.legal_moves
                and clean == deterministic_strategic_fallback(mode, payload, board_before)):
            return []
    errors.extend(screen(mode, payload, board_before, clean))
    if mode == "hint":
        if board_before.is_check():
            for m in board_before.legal_moves:
                san = board_before.san(m)
                if re.search(r"(?<!\w)" + re.escape(san) + r"(?!\w)", clean):
                    errors.append(f"hint leaked legal move {san}")
                    break
            evas = payload.get("evasions", {})
            if not evas.get("block") and any(w in low for w in ("block", "interpos")):
                if not any(neg in low for neg in ("cannot block", "can't block", "no block", "unable to block", "cannot be blocked", "can't be blocked", "unblockable")):
                    errors.append("suggested impossible block")
            if not evas.get("capture") and (re.search(r"\bcaptur", low) or "take the" in low):
                if not any(neg in low for neg in ("cannot capture", "can't capture", "no capture", "cannot take", "can't take")):
                    errors.append("suggested impossible capture")
            if not evas.get("king") and any(w in low for w in ("move the king", "king move", "king escape", "escape square", "step away")):
                if not any(neg in low for neg in ("no king", "cannot move the king", "can't move the king", "no escape", "no safe square", "boxed in")):
                    errors.append("suggested impossible king move")
            # Verify checking line geometry when a single checker exists
            checkers = list(board_before.checkers())
            if len(checkers) == 1:
                c_sq = checkers[0]
                c_name = chess.square_name(c_sq)
                if c_name not in clean:
                    errors.append(f"missing checker square {c_name}")
                k_sq = board_before.king(board_before.turn)
                kind, exact_line = _exact_line_kind(c_sq, k_sq)
                c_piece = board_before.piece_type_at(c_sq)
                m_line = re.search(r"(?:along|trace) the ([a-h]-file|(?:first|second|third|fourth|fifth|sixth|seventh|eighth) rank|diagonal)", low)
                if m_line:
                    claimed = m_line.group(1)
                    if c_piece in (chess.KNIGHT, chess.PAWN):
                        if not (c_piece == chess.PAWN and claimed == "diagonal"):
                            errors.append(f"wrong check line '{claimed}' for {chess.piece_name(c_piece)}")
                    elif exact_line and claimed != exact_line:
                        errors.append(f"wrong check line '{claimed}' (actual: {exact_line})")
        else:
            hidden = payload.get("_hidden_best_san", "")
            if hidden and re.search(r"(?<!\w)" + re.escape(hidden) + r"(?!\w)", clean):
                errors.append(f"hint leaked best move {hidden}")
        return errors

    if mode == "analyst":
        opts = payload.get("options", [])
        for o in opts:
            if o["san"] not in clean:
                errors.append(f"missing candidate {o['san']}")
        # Verify check-line geometry if either option gives check
        for o in opts:
            if o.get("check"):
                ba = board_before.copy()
                m = ba.parse_san(o["san"])
                ba.push(m)
                k_sq = ba.king(ba.turn)
                kind, exact_line = _exact_line_kind(m.to_square, k_sq)
                m_line = re.search(r"gives check[^.]{0,50}along the ([a-h]-file|(?:first|second|third|fourth|fifth|sixth|seventh|eighth) rank|diagonal)", low)
                if m_line and exact_line and m_line.group(1) != exact_line:
                    errors.append(f"wrong check line '{m_line.group(1)}' (actual: {exact_line})")
        # Verify checkmate mention if any candidate delivers mate
        if any(o.get("mate") for o in opts) and "mate" not in low:
            errors.append("missed checkmate in analyst candidate")
        return errors

    # Played-move modes: commentator, coach, teacher
    played = payload.get("played", {})
    san = played.get("san", "")
    if san and san not in clean:
        errors.append(f"missing played move {san}")
    b_after = board_before.copy()
    move = board_before.parse_san(san)
    b_after.push(move)

    if ("#" in clean or "checkmate" in low) and not b_after.is_checkmate():
        errors.append("false checkmate claim")
    if b_after.is_checkmate() and "mate" not in low:
        errors.append("missed checkmate announcement")

    # Catch "clears <sq> so the <piece> on <sq>..." (the vacated square is now empty)
    m_clear = re.search(r"clears ([a-h][1-8]) so the (?:pawn|knight|bishop|rook|queen|king) on ([a-h][1-8])", low)
    if m_clear and m_clear.group(1) == m_clear.group(2):
        errors.append(f"vacated square {m_clear.group(1)} cannot still hold a piece")

    # Verify piece-on-square claims against pre- and post-move boards
    for p_name, sq_s in re.findall(r"\b(pawn|knight|bishop|rook|queen|king)\s+on\s+([a-h][1-8])\b", low):
        sq_i = chess.parse_square(sq_s)
        pb = board_before.piece_at(sq_i)
        pa = b_after.piece_at(sq_i)
        if not ((pb and chess.piece_name(pb.piece_type) == p_name) or (pa and chess.piece_name(pa.piece_type) == p_name)):
            errors.append(f"wrong piece location: {p_name} on {sq_s}")

    # Verify "controls <sq> [and <sq>] in the center" against actual post-move attacks
    post_attacks = {chess.square_name(s) for s in b_after.attacks(move.to_square)}
    for m_ctrl in re.finditer(r"controls ([a-h][1-8])(?: and ([a-h][1-8]))? in the center", low):
        for g in (m_ctrl.group(1), m_ctrl.group(2)):
            if g and g not in post_attacks:
                errors.append(f"moved piece does not control {g}")

    # Verify "<piece> on <sq1> reaches <sq2> along the <line>" geometry
    for m_open in re.finditer(
        r"(?:queen|rook|bishop) on ([a-h][1-8]) reaches ([a-h][1-8]) along the ([a-h]-file|(?:first|second|third|fourth|fifth|sixth|seventh|eighth) rank|diagonal)",
        low,
    ):
        _, actual_line = _exact_line_kind(chess.parse_square(m_open.group(1)), chess.parse_square(m_open.group(2)))
        if actual_line and m_open.group(3) != actual_line:
            errors.append(f"wrong opened line '{m_open.group(3)}' for {m_open.group(1)}->{m_open.group(2)} (actual: {actual_line})")

    # Verify "brings the <piece> off the back rank to <sq>" is not landing on rank 1 or 8
    m_back = re.search(r"brings the (?:knight|bishop|rook|queen) off the back rank to ([a-h][1-8])", low)
    if m_back and m_back.group(1)[1] in ("1", "8"):
        errors.append(f"destination {m_back.group(1)} is on the back rank, not off it")

    # Verify check-line geometry when the played move gives check
    if b_after.is_check():
        k_sq = b_after.king(b_after.turn)
        c_piece = b_after.piece_type_at(move.to_square)
        _, exact_line = _exact_line_kind(move.to_square, k_sq)
        m_line = re.search(r"(?:gives check|check)[^.]{0,50}along the ([a-h]-file|(?:first|second|third|fourth|fifth|sixth|seventh|eighth) rank|diagonal)", low)
        if m_line:
            claimed = m_line.group(1)
            if c_piece == chess.KNIGHT:
                errors.append(f"knight check cannot be along {claimed}")
            elif exact_line and claimed != exact_line:
                errors.append(f"wrong check line '{claimed}' (actual: {exact_line})")

    # Catch "blocking the check" on a knight check capture
    if board_before.is_check() and "blocking the check" in low:
        checkers = list(board_before.checkers())
        if len(checkers) == 1 and board_before.piece_type_at(checkers[0]) == chess.KNIGHT:
            errors.append("cannot block a knight check")

    # Catch calling a pawn "passed" when enemy pawns exist ahead on same/adjacent files
    if "passed pawn" in low and played.get("piece") == "pawn":
        to_sq = move.to_square
        f_idx, r_idx = chess.square_file(to_sq), chess.square_rank(to_sq)
        enemy = not board_before.turn
        blocked_or_guarded = False
        for ef in range(max(0, f_idx - 1), min(7, f_idx + 1) + 1):
            ranks = range(r_idx + 1, 8) if board_before.turn else range(0, r_idx)
            for er in ranks:
                ep = b_after.piece_at(chess.square(ef, er))
                if ep and ep.color == enemy and ep.piece_type == chess.PAWN:
                    blocked_or_guarded = True
                    break
        if blocked_or_guarded:
            errors.append(f"pawn on {chess.square_name(to_sq)} is not passed")

    return errors


def deterministic_strategic_fallback(mode: str, payload: dict, board_before: chess.Board) -> str:
    """Conservative fallbacks, screened again before display."""
    side = payload.get("side", _side(board_before.turn))
    opp = "Black" if side == "White" else "White"

    if mode == "hint":
        if board_before.is_check():
            chks = payload.get("checking", [])
            chk_desc = " and ".join(chks) if chks else "an opposing piece"
            evas = payload.get("evasions", {})
            opts = []
            if evas.get("capture"):
                opts.append("capturing the checking piece")
            if evas.get("block"):
                opts.append(f"interposing a piece ({evas['block']} legal block{'s' if evas['block'] > 1 else ''})")
            if evas.get("king"):
                opts.append(f"moving the king ({evas['king']} safe square{'s' if evas['king'] > 1 else ''})")
            opts_str = ", ".join(opts) if opts else "your legal check evasions"
            return f"Your king is in check from the {chk_desc}. Compare {opts_str} and check for follow-up tactics or checks before deciding."
        focus = payload.get("focus_piece", "your most active piece")
        targets = payload.get("idea_targets", [])
        if payload.get("is_castle"):
            return f"Look at improving your king safety and connecting your rooks before opening more lines."
        if targets:
            return f"Look closely at your {focus} — it can create concrete pressure toward the {targets[0]}. Check {opp}'s strongest reply first."
        return f"Focus on improving your {focus} to a more active square while keeping your pieces coordinated."

    if mode == "analyst":
        opts = payload.get("options", [])
        if len(opts) >= 2:
            a, b = opts[0], opts[1]
            a_desc = "delivers checkmate" if a.get("mate") else (f"attacks the {a['targets'][0]}" if a.get("targets") else f"moves the {a['piece']} to {a['destination']}")
            b_desc = "delivers checkmate" if b.get("mate") else (f"attacks the {b['targets'][0]}" if b.get("targets") else f"moves the {b['piece']} to {b['destination']}")
            closeness = "Engine scores are close, leaving a practical choice of plan." if payload.get("within_30_at_both") or payload.get("close_in_search") else f"Stockfish prefers {a['san']} over {b['san']} here."
            return f"With {a['san']}, {side} {a_desc}, whereas {b['san']} {b_desc}. {closeness}"
        if opts:
            return f"Only one evaluated move is available here: {opts[0]['san']}. No comparison is available."
        return "No reliable candidate scores are available."

    pl = payload["played"]
    san = pl["san"]
    legal = board_before.parse_san(san)
    if board_before.is_en_passant(legal):
        victim = chess.square(chess.square_file(legal.to_square), chess.square_rank(legal.from_square))
        return f"{side} plays {san} en passant, removing the pawn on {chess.square_name(victim)}." + (" Checkmate." if pl.get("mate") else "")
    if pl.get("mate"):
        if pl.get("capture"):
            return f"{side}'s {san} captures the {pl['capture']} on {pl['destination']} and delivers checkmate! The opposing king has no legal escape."
        return f"{side}'s {san} delivers checkmate! The opposing king has no legal escape."
    if pl.get("castle"):
        base = f"{side} castles with {san}, tucking the king to {pl['destination']}."
    elif pl.get("capture"):
        base = f"{side}'s {san} captures the {pl['capture']} on {pl['destination']}."
    elif pl.get("check"):
        base = f"{side}'s {san} delivers check to the opposing king."
    elif pl.get("targets"):
        base = f"{side}'s {san} attacks the {pl['targets'][0]}."
    elif pl.get("guards"):
        base = f"{side}'s {san} reinforces the {pl['guards'][0]}."
    else:
        base = f"{side} plays {san}, moving the {pl['piece']} from {pl['origin']} to {pl['destination']}."

    if mode == "commentator":
        if payload.get("possible_reply"):
            return f"{base} Watch for {opp}'s possible reply {payload['possible_reply']}."
        return base

    if mode == "teacher":
        principle = "Coordinate pieces toward active squares and check forcing replies before committing."
        if pl.get("castle"):
            principle = "King safety and rook connection are core opening priorities."
        elif pl.get("targets"):
            principle = "Check whether the target can capture the attacker before counting on a gain of time."
        tail = ""
        if payload.get("stronger_line"):
            sl = payload["stronger_line"]
            tail = f" Compare this with Stockfish's preference {sl[0]}" + (f", where {opp} may reply {sl[1]}." if len(sl) > 1 else ".")
        elif pl.get("legal_captures_of_mover"):
            tail = f" Check {opp}'s capture {pl['legal_captures_of_mover'][0]} before relying on the piece."
        return f"{base} {principle}{tail}"

    # coach mode
    if payload.get("stronger_line"):
        sl = payload["stronger_line"]
        return f"{base} Compare this with Stockfish's choice {sl[0]}" + (f" and check how you would answer {opp}'s possible {sl[1]}." if len(sl) > 1 else ".")
    if pl.get("legal_captures_of_mover"):
        return f"{base} Start by calculating {opp}'s capture {pl['legal_captures_of_mover'][0]} before planning the follow-up."
    return f"{base} Look at which lines {opp} can challenge next and keep your pieces defended."


def prepare_prompt(
    mode: str,
    board_before: chess.Board,
    model: str,
    move: chess.Move | None = None,
    best_packed: dict | None = None,
    played_packed: dict | None = None,
    alt_packed: dict | None = None,
    call_model: bool = True,
    context_level: str = "history",
    hypothetical: bool = False,
) -> tuple:
    """Build runtime and dataset messages in the requested communication mode."""
    sys_prompt, payload = build_live_payload(
        mode, board_before, move=move, best_packed=best_packed,
        played_packed=played_packed, alt_packed=alt_packed,
    )
    ctx = after_move(board_before,move) if move and mode in ("commentator","coach","teacher") and not hypothetical else narrative(board_before)
    if context_level not in ("lookup","history"):raise ValueError("Unknown context level")
    if mode != "hint":
        payload["opening"] = ctx["opening_label"]
        if context_level == "history":
            payload["game_context"] = {k:ctx[k] for k in ("recent","link","threefold") if k in ctx}
        sys_prompt += " Opening names are displayed separately. Do not name openings or invent earlier moves. Distinguish candidate moves from replies. Use recent moves only as background."
    if hypothetical:
        sys_prompt += " This is a proposed continuation, not a move already played."
    user_payload = {k: v for k, v in payload.items() if not k.startswith("_")}
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
    ]

    return messages, payload, ctx


import os

def coach_strategic(
    mode: str,
    board_before: chess.Board,
    model: str,
    move: chess.Move | None = None,
    best_packed: dict | None = None,
    played_packed: dict | None = None,
    alt_packed: dict | None = None,
    call_model: bool = True,
    context_level: str | None = None,
    hypothetical: bool = False,
) -> dict:
    """Generate a grounded strategic explanation in the requested communication mode."""
    context_level = context_level or os.getenv("CHESS_COACH_CONTEXT", "lookup")
    messages, payload, ctx = prepare_prompt(mode, board_before, model, move, best_packed,
                                            played_packed, alt_packed, call_model, context_level, hypothetical)
    raw_text = ""
    seconds = 0.0
    errors: list[str] = []
    used_fallback = False

    insufficient = mode=="analyst" and len(payload["options"])<2
    if call_model and not insufficient:
        t0 = time.perf_counter()
        try:
            resp = ollama_local(
                "chat",
                {
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0, "seed": 29, "num_ctx": 4096, "num_predict": 240},
                    "think": False,
                    "keep_alive": "5m",
                },
            )
            raw_text = resp["message"]["content"].strip()
            seconds = round(time.perf_counter() - t0, 2)
            errors = verify_strategic_output(mode, payload, board_before, raw_text)
        except Exception as exc:
            seconds = round(time.perf_counter() - t0, 2)
            errors = [f"model call failed: {exc}"]
    else:
        errors = ["insufficient comparable searches" if insufficient else "deterministic mode"]

    if errors:
        text = deterministic_strategic_fallback(mode, payload, board_before)
        used_fallback = True
    else:
        text = raw_text

    checks = verify_strategic_output(mode,payload,board_before,text)
    if checks and not insufficient:
        errors.extend(checks)
        if mode=="hint":text="Consider the legal replies and check the opponent's next threat."
        elif mode=="analyst":text="Compare the engine lines on the board."
        else:text=f"{payload['side']} plays {payload['played']['san']}."
    if hypothetical and mode in ("coach","teacher"):text="Candidate line: "+text
    if mode=="commentator" and ctx["announce"]:text=ctx["announce"]+" — "+text
    if mode=="commentator" and ctx["threefold"]:text+=" This position has occurred at least three times."
    return {
        "context":ctx, "verification":"limited prose checks" if not used_fallback else "board fallback" if not checks else "limited evidence",
        "mode": f"strategic_{mode}",
        "style": mode,
        "model": f"{model} (fallback)" if used_fallback and call_model else (model if call_model else "Board + Stockfish"),
        "pattern": mode.capitalize(),
        "text": text,
        "verified": used_fallback and not checks,
        "fallback": used_fallback,
        "errors": errors,
        "attempts": 1 if call_model and not insufficient else 0,
        "seconds": seconds,
    }
