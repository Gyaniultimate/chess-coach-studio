"""Build versioned, mode-balanced, board-verified v2 training release (outputs/v2/release_v2).

Preserves outputs/v2/release_1000/ and all validation/holdout sets strictly untouched.
Composition: 1,100 unique games & positions (exact 550 White / 550 Black):
  - 200 Tactical JSON (exact immutable v1 board-evidence-1 corpus: 116 W / 84 B)
  - 180 Analyst      (84 W / 96 B, close candidate pairs <= 30 cp at 10k & 30k)
  - 180 Hint         (86 W / 94 B, check evasions with exact ray geometry & zero SAN leaks)
  - 180 Teacher      (88 W / 92 B, opening/pawns/endgame with explicit reusable principles)
  - 180 Coach        (88 W / 92 B, positional/strategy/defense with concrete next action)
  - 180 Commentator  (88 W / 92 B, concise factual live commentary naming side + SAN)
"""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import chess

from .expand import blocked
from .preflight import DATA, corpus
from .splits import OUT
from .strategic import features, label, sq
from .strategic_dev import DEST as SDEV_DIR, make as make_strategic_prompt, read as read_jl
from .test_stockfish import save
from .v2_games import ROOT, pos

DEST = ROOT / "release_v2"
STRATEGIC_SYSTEM = (
    "You are a chess coach. Use only the supplied evidence. Describe the played move or "
    "compare the candidate moves. Distinguish possible replies from actual play. "
    "Give concise plain English with SAN, tailored to the requested mode."
)
HINT_SYSTEM = (
    "Give a short defensive hint. Identify the checking piece and legal ways to respond "
    "without giving the answer move."
)

# Exact per-mode White/Black targets summing to 434 W + 466 B = 900 strategic
# Combined with 200 tactical (116 W + 84 B) -> exact 550 W / 550 B = 1,100 total!
MODE_TARGETS = {
    "analyst": {"w": 84, "b": 96},
    "hint": {"w": 86, "b": 94},
    "teacher": {"w": 88, "b": 92},
    "coach": {"w": 88, "b": 92},
    "commentator": {"w": 88, "b": 92},
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_bytes(b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in rows))


def seed_for(gid: str) -> int:
    return int(hashlib.sha256(("v2_rel_" + gid).encode()).hexdigest()[:8], 16)


def rank_word(rank_idx: int) -> str:
    return ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"][rank_idx]


def line_geometry(src_sq_name: str, dst_sq_name: str) -> str:
    s1, s2 = chess.parse_square(src_sq_name), chess.parse_square(dst_sq_name)
    f1, r1 = chess.square_file(s1), chess.square_rank(s1)
    f2, r2 = chess.square_file(s2), chess.square_rank(s2)
    if f1 == f2:
        return f"the {chess.FILE_NAMES[f1]}-file"
    if r1 == r2:
        return f"the {rank_word(r1)} rank"
    return "the diagonal"


def describe_opened(opened_entry: list[str], origin_sq: str, variant: int) -> str:
    who, where = opened_entry
    who_sq = who.split()[-1]
    geom = line_geometry(who_sq, where)
    opts = [
        f"clears {origin_sq} so the {who} reaches {where} along {geom}",
        f"opens {geom} for the {who} toward {where}",
        f"gives the {who} reach along {geom} to {where}",
    ]
    return opts[variant % len(opts)]


def check_ray_desc(board: chess.Board, checker_sq: int, king_sq: int) -> tuple[str, bool]:
    """Return (geometry description, is_slider)."""
    pt = board.piece_type_at(checker_sq)
    if pt == chess.KNIGHT:
        return "knight check", False
    if pt == chess.PAWN:
        return "pawn check", False
    return line_geometry(sq(checker_sq), sq(king_sq)), True


def rooks_connected(board_after: chess.Board, color: bool) -> bool:
    rooks = list(board_after.pieces(chess.ROOK, color))
    return len(rooks) == 2 and rooks[1] in board_after.attacks(rooks[0])


def opp_name(side: str) -> str:
    return "Black" if side == "White" else "White"


def cap_first(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


def feature_clauses(board: chess.Board, move: chess.Move, f: dict, seed: int) -> list[tuple[str, str]]:
    """Return prioritized list of (tag, verified_clause) strictly derived from board + f."""
    after = board.copy()
    after.push(move)
    c = board.turn
    p, o, d, side = f["piece"], f["origin"], f["destination"], f["side"]
    a = f["after"]
    out: list[tuple[str, str]] = []

    if f["castle"]:
        rook_dst = ("f" if d[0] == "g" else "d") + d[1]
        shield = a["pawn_shield"]
        if shield and rooks_connected(after, c):
            out.append(("castle", f"tucks the king on {d} behind {', '.join(shield)}, brings the rook to {rook_dst}, and connects the rooks"))
        elif shield:
            out.append(("castle", f"moves the king to {d} behind pawn cover on {', '.join(shield)} and brings the rook to {rook_dst}"))
        else:
            out.append(("castle", f"moves the king to {d} and activates the rook on {rook_dst}"))

    if f["in_check"]:
        if p == "king":
            out.append(("escape", f"steps the king out of check to {d}"))
        elif f["capture"]:
            out.append(("escape", f"answers the check by capturing the {f['capture']} on {d}"))
        else:
            out.append(("escape", f"blocks the check on {d} with the {p}"))

    if f["capture"] and not f["in_check"]:
        if board.is_en_passant(move):
            out.append(("take", f"captures en passant on {d}"))
        elif f["check"]:
            out.append(("take", f"captures the {f['capture']} on {d} with check"))
        else:
            ph = [
                f"captures the {f['capture']} on {d}",
                f"removes the {f['capture']} on {d}",
                f"takes the {f['capture']} on {d}",
            ]
            out.append(("take", ph[seed % len(ph)]))
    elif f["check"] and not f["capture"]:
        chk_king = label(after, after.king(not c))
        geom = line_geometry(d, sq(after.king(not c))) if p in ("queen", "rook", "bishop") else ""
        if geom:
            out.append(("check", f"gives check to the {chk_king} along {geom}"))
        else:
            out.append(("check", f"gives check to the {chk_king}"))

    if f["targets"] and not f["castle"]:
        non_king = [t for t in f["targets"] if not t.startswith("king ")]
        if len(non_king) >= 2:
            out.append(("attack", f"attacks both the {non_king[0]} and the {non_king[1]}"))
        elif len(non_king) == 1:
            ph = [
                f"attacks the {non_king[0]}",
                f"puts pressure on the {non_king[0]}",
                f"targets the {non_king[0]}",
            ]
            out.append(("attack", ph[seed % len(ph)]))

    if f["pawn_supported_outpost"]:
        out.append(("outpost", f"plants the knight on {d}, supported by a pawn with no opposing pawn able to drive it away"))

    if p == "pawn" and d in a["passed"]:
        if d in a["isolated"]:
            out.append(("pass", f"advances an isolated passed pawn to {d}"))
        else:
            out.append(("pass", f"pushes a passed pawn to {d}"))
    elif p == "pawn" and d in ("e4", "d4", "e5", "d5"):
        out.append(("occupy", f"claims central space on {d}"))

    if p == "rook" and d[0] in a["open_files"]:
        out.append(("file", f"places the rook on the open {d[0]}-file"))

    if o in f["before"]["home_minors"] and d[1] != o[1]:
        ph = [
            f"develops the {p} from {o} to {d}",
            f"brings the {p} off the back rank to {d}",
        ]
        out.append(("develop", ph[seed % len(ph)]))

    if f["guards"] and not f["castle"]:
        if len(f["guards"]) >= 2:
            out.append(("guard", f"supports the {f['guards'][0]} and the {f['guards'][1]}"))
        else:
            ph = [
                f"supports the {f['guards'][0]}",
                f"defends the {f['guards'][0]}",
                f"reinforces the {f['guards'][0]}",
            ]
            out.append(("guard", ph[(seed + 1) % len(ph)]))

    if f["central"] and not f["castle"]:
        out.append(("center", f"controls {' and '.join(f['central'])} in the center"))

    if f["opened"]:
        out.append(("line", describe_opened(f["opened"][0], o, seed)))

    if p == "pawn" and d in a["isolated"] and d not in a["passed"]:
        out.append(("iso", f"leaves the pawn on {d} isolated without a neighboring pawn to defend it"))

    if p == "king" and not f["castle"] and d in ("d4", "e4", "d5", "e5"):
        out.append(("king", f"centralizes the king on {d}"))

    if f["gains"] and not f["castle"]:
        out.append(("gain", f"gains control of {f['gains'][0]} from {d}"))

    return out


def order_clauses(clauses: list[tuple[str, str]], priority: list[str]) -> list[tuple[str, str]]:
    rank = {k: i for i, k in enumerate(priority)}
    return sorted(clauses, key=lambda kv: rank.get(kv[0], 99))


def build_hint_answer(board: chess.Board, ctx: dict, seed: int) -> str:
    checkers = list(board.checkers())
    evas = ctx["evasions"]
    king_sq = board.king(board.turn)
    has_k, has_c, has_b = evas.get("king", 0), evas.get("capture", 0), evas.get("block", 0)

    if len(checkers) == 1:
        csq = checkers[0]
        cname = label(board, csq)
        geom, is_slider = check_ray_desc(board, csq, king_sq)
        if not is_slider:
            openers = [
                f"The {cname} is giving check, and a {geom} cannot be blocked.",
                f"You cannot block the check from the {cname}.",
                f"Start with the {cname}, which delivers an unblockable {geom}.",
            ]
        else:
            openers = [
                f"The {cname} is checking along {geom}.",
                f"Trace {geom} from the checking {cname}.",
                f"Start with the check from the {cname} along {geom}.",
            ]
        s1 = openers[seed % len(openers)]
    else:
        names = " and the ".join(ctx["checking"])
        s1 = f"Both the {names} are giving double check, so only king moves are legal."

    # Build strictly legal evasion guidance (no SAN moves!)
    cats = []
    if has_c:
        cats.append("capturing the checking piece" if has_c == 1 else f"choosing among {has_c} ways to capture the checker")
    if has_b:
        cats.append("blocking the line" if has_b == 1 else f"interposing a piece ({has_b} legal blocks)")
    if has_k:
        cats.append("moving the king" if has_k == 1 else f"stepping the king to one of {has_k} safe squares")

    if len(cats) == 3:
        mids = [
            f"Compare {cats[0]}, {cats[1]}, and {cats[2]}.",
            f"You have all three defensive options: {cats[0]}, {cats[1]}, or {cats[2]}.",
        ]
        endings = [
            "Check which defense leaves the fewest pieces undefended.",
            "Look at the opponent's next forcing move after each option.",
        ]
    elif len(cats) == 2:
        mids = [
            f"Compare {cats[0]} with {cats[1]}.",
            f"Your legal defenses are {cats[0]} or {cats[1]}.",
        ]
        if has_c and has_k:
            endings = [
                "Check what the capturing piece would stop guarding and how exposed the king stays.",
                "Look for any recapture or follow-up check before deciding.",
            ]
        elif has_b and has_k:
            endings = [
                "Pay attention to whether the blocking piece is defended and whether the king avoids another check.",
                "Compare piece coordination and king safety under both choices.",
            ]
        else:
            endings = [
                "Check whether the capturing piece stays safe or whether a block keeps better coordination.",
                "Compare what each response leaves attacked on the next move.",
            ]
    else:
        if has_k:
            mids = [f"Here the king must move, with {has_k} safe square{'s' if has_k > 1 else ''} available."]
            endings = [
                "Compare each escape square for exposure to a follow-up check.",
                "Pick the square that keeps the king closest to its defenders.",
            ]
        elif has_c:
            mids = [f"The only way out is capturing the checker ({has_c} legal capture{'s' if has_c > 1 else ''})."]
            endings = [
                "Compare what each capturing piece stops defending and check any recapture.",
                "Check which recapture leaves your king safest.",
            ]
        else:
            mids = [f"Your king has no escape square, so look among the {has_b} legal blocks."]
            endings = [
                "Compare how well each potential blocker is protected.",
                "Check which interposition avoids exposing another target.",
            ]

    s2 = mids[(seed + 1) % len(mids)]
    s3 = endings[(seed + 2) % len(endings)]
    return f"{s1} {s2} {s3}"


def build_analyst_answer(board: chess.Board, ctx: dict, e: dict, seed: int) -> str:
    m1 = board.parse_uci(e["high"][0]["pv"][0])
    m2 = board.parse_uci(e["high"][1]["pv"][0])
    f1, f2 = features(board, m1), features(board, m2)
    san1, san2 = f1["san"], f2["san"]
    opp = opp_name(f1["side"])
    prio = ["castle", "take", "check", "attack", "outpost", "file", "develop", "guard", "center", "line", "gain"]
    c1 = order_clauses(feature_clauses(board, m1, f1, seed), prio)
    c2 = order_clauses(feature_clauses(board, m2, f2, seed + 3), prio)
    if not c1 or not c2:
        return ""
    d1 = c1[0][1]
    d2 = c2[0][1]
    # Add a distinct secondary detail if clauses collided
    if d1 == d2:
        if len(c2) > 1:
            d2 = c2[1][1]
        elif len(c1) > 1:
            d1 = c1[1][1]
        else:
            return ""

    cap1 = f", though {opp} can reply {f1['legal_captures_of_mover'][0]}" if f1["legal_captures_of_mover"] else ""
    cap2 = f", though {opp} can answer {f2['legal_captures_of_mover'][0]}" if f2["legal_captures_of_mover"] else ""

    closers = [
        "Both searches rate these candidates closely, leaving a practical choice of plan.",
        "The small evaluation gap keeps both continuations competitive.",
        "Neither search shows a decisive preference, so compare the resulting piece activity.",
        "Both options score within a narrow margin in both searches.",
    ]
    openers = [
        f"{san1} {d1}{cap1}. The alternative {san2} {d2}{cap2}. {closers[seed % len(closers)]}",
        f"Both {san1} and {san2} are competitive here. With {san1}, {f1['side']} {d1}{cap1}, whereas {san2} {d2}{cap2}.",
        f"With {san1}, {f1['side']} {d1}{cap1}. Alternatively, {san2} {d2}{cap2}. {closers[(seed + 1) % len(closers)]}",
    ]
    return openers[seed % len(openers)]


def build_teacher_answer(board: chess.Board, move: chess.Move, f: dict, ctx: dict, area: str, seed: int) -> str:
    prio = {
        "opening": ["castle", "develop", "occupy", "line", "center", "attack", "guard", "take"],
        "pawns": ["pass", "take", "attack", "line", "occupy", "center", "iso", "guard", "gain"],
        "endgame": ["pass", "king", "take", "check", "file", "attack", "guard", "iso", "gain"],
    }[area]
    clauses = order_clauses(feature_clauses(board, move, f, seed), prio)
    if not clauses:
        return ""
    k1, d1 = clauses[0]
    extra = next((d for k, d in clauses[1:] if k != k1 and k not in ("gain", "take")), None)
    san, side, opp = f["san"], f["side"], opp_name(f["side"])

    # Concrete position-grounded sentence
    if extra:
        s1_opts = [
            f"{side}'s {san} {d1} and {extra}.",
            f"With {san}, {side} {d1} and {extra}.",
        ]
    else:
        s1_opts = [
            f"{side}'s {san} {d1}.",
            f"With {san}, {side} {d1}.",
        ]
    s1 = s1_opts[seed % len(s1_opts)]

    # Reusable chess principle genuinely matched to the verified board feature!
    principles = {
        "castle": [
            "Castling early safeguards the king and brings a rook toward central files.",
            "King safety and rook coordination usually matter more than grabbing side pawns.",
        ],
        "develop": [
            "Developing minor pieces toward active squares builds coordination before launching an attack.",
            "Every developing move that also controls central squares or adds a threat gains valuable time.",
        ],
        "occupy": [
            "Controlling central squares restricts opposing pieces and opens diagonals for your own.",
            "Central pawns gain space and help free minor pieces, as long as they can be supported.",
        ],
        "pass": [
            "A passed pawn forces opposing pieces onto defense, so compare promotion speed against enemy counterplay.",
            "Advancing a passed pawn is strongest when your pieces or king can support its path.",
        ],
        "iso": [
            "An isolated pawn lacks neighboring pawn support, so active piece placement is essential to defend it.",
            "When a pawn becomes isolated, watch the square directly in front of it and keep pieces active.",
        ],
        "king": [
            "In the endgame the king becomes an active fighting piece that should move toward the center and weak pawns.",
            "Active king placement often decides endgames by reaching key pawns before the opponent.",
        ],
        "file": [
            "Rooks belong on open files where they can pressure targets or look for an entry square.",
            "Controlling an open file only pays off once a rook can penetrate or tie down enemy defenders.",
        ],
        "line": [
            "A pawn or piece move often does double duty by vacating a square to open lines for pieces behind it.",
            "Look beyond the moving piece itself—clearing a line frequently activates a bishop, rook, or queen.",
        ],
        "attack": [
            "An active attack only works if the attacking piece survives the opponent's replies.",
            "Creating concrete threats forces the opponent to react, provided your own pieces stay defended.",
        ],
        "check": [
            "A check forces an immediate reply, but lasting piece activity matters more than a one-move check.",
            "Always judge a check by where your pieces stand after the opponent answers it.",
        ],
        "outpost": [
            "A knight anchored on a pawn-supported outpost exerts lasting pressure because opposing pawns cannot chase it away.",
        ],
        "guard": [
            "Overprotecting key squares and pieces frees the rest of your army to play actively.",
            "Solid defense prevents tactical surprises before you shift to an active plan.",
        ],
        "center": [
            "Central control gives your pieces flexible routes to both flanks.",
        ],
        "take": [
            "Before every exchange, evaluate which pieces remain active and how the pawn structure changes.",
        ],
    }
    p_list = principles.get(k1, ["Good moves combine a concrete immediate purpose with long-term piece coordination."])
    s2 = p_list[(seed + 1) % len(p_list)]

    # Grounded caution / comparison (explicitly separating opponent captures & stronger_line)
    s3 = ""
    if f["legal_captures_of_mover"]:
        caps = f["legal_captures_of_mover"][:2]
        cap_str = " or ".join(caps)
        if board.is_en_passant(chess.Move.from_uci(board.parse_san(caps[0]).uci())) if False else ("ep" in caps[0]):
            s3 = f"Watch {opp}'s legal capture {cap_str} before counting on the {f['piece']} to stay there."
        else:
            s3 = f"Because {opp} can legally answer with {cap_str}, calculate the recapture before relying on the {f['piece']}."
    elif "stronger_line" in ctx:
        sl = ctx["stronger_line"]
        if len(sl) >= 2:
            s3 = f"Compare this with Stockfish's preference {sl[0]}, where {opp} can reply {sl[1]}."
        else:
            s3 = f"Compare this with Stockfish's preference {sl[0]}."
    elif "possible_reply" in ctx:
        s3 = f"Check how you would follow up if {opp} answers with {ctx['possible_reply']}."
    return " ".join(x for x in (s1, s2, s3) if x)


def build_coach_answer(board: chess.Board, move: chess.Move, f: dict, ctx: dict, area: str, seed: int) -> str:
    prio = {
        "positional": ["outpost", "attack", "guard", "center", "line", "develop", "gain"],
        "strategy": ["castle", "file", "line", "attack", "guard", "center", "gain"],
        "defense": ["escape", "take", "guard", "attack", "line", "gain"],
    }[area]
    clauses = order_clauses(feature_clauses(board, move, f, seed), prio)
    if not clauses:
        return ""
    k1, d1 = clauses[0]
    extra = next((d for k, d in clauses[1:] if k != k1 and k not in ("gain", "take", "escape")), None)
    san, side, opp = f["san"], f["side"], opp_name(f["side"])

    if extra:
        s1_opts = [
            f"{san} {d1} and {extra}.",
            f"With {san}, {side} {d1} and {extra}.",
        ]
    else:
        s1_opts = [
            f"{san} {d1}.",
            f"{side} plays {san}, which {d1}.",
        ]
    s1 = s1_opts[seed % len(s1_opts)]

    # Objective 2: Concrete next question, calculation, or alternative (ALWAYS present!)
    if f["legal_captures_of_mover"]:
        cap = f["legal_captures_of_mover"][0]
        s2_opts = [
            f"Start by calculating {opp}'s capture {cap} before assuming the {f['piece']} is safe.",
            f"Check {opp}'s reply {cap} first—does the resulting exchange favor {side}?",
        ]
        s2 = s2_opts[seed % len(s2_opts)]
    elif "stronger_line" in ctx:
        sl = ctx["stronger_line"]
        if len(sl) >= 2:
            s2_opts = [
                f"Compare this with Stockfish's choice {sl[0]} and check how you would answer {opp}'s possible {sl[1]}.",
                f"Stockfish prefers {sl[0]} here; compare that setup against a possible {sl[1]} by {opp}.",
            ]
            s2 = s2_opts[seed % len(s2_opts)]
        else:
            s2 = f"Compare this with Stockfish's preferred {sl[0]} to see which keeps stronger piece activity."
    elif "possible_reply" in ctx:
        rep = ctx["possible_reply"]
        s2 = f"Plan your follow-up now in case {opp} responds with {rep}."
    elif f["loose"]:
        s2 = f"Before pushing further, check whether the undefended {f['loose'][0]} needs protection."
    elif f["piece"] == "rook" and f["destination"][0] in f["after"]["open_files"]:
        s2 = f"Look up the open {f['destination'][0]}-file for an entry square and check whether {opp} can contest it."
    elif f["castle"]:
        s2 = "Now look for an open or half-open file where your rooks can work together."
    elif f["in_check"]:
        s2 = f"After resolving the check, look at which lines {opp} could still use against your king."
    elif f["targets"]:
        s2 = f"Can {opp} defend the {f['targets'][0]} while improving a piece, or does this win time?"
    else:
        s2 = f"Check which of your remaining pieces is least active and how to bring it into the plan."
    return f"{s1} {s2}"


def build_commentator_answer(board: chess.Board, move: chess.Move, f: dict, seed: int) -> str:
    prio = ["take", "check", "castle", "attack", "develop", "line", "guard", "center", "gain"]
    clauses = order_clauses(feature_clauses(board, move, f, seed), prio)
    if not clauses:
        return ""
    k1, d1 = clauses[0]
    extra = next((d for k, d in clauses[1:] if k != k1 and k not in ("gain", "take")), None)
    san, side = f["san"], f["side"]
    if extra:
        opts = [
            f"{side} plays {san}, which {d1} and {extra}.",
            f"{side}'s {san} {d1}. The move also {extra}.",
        ]
    else:
        opts = [
            f"{side} plays {san}, which {d1}.",
            f"{side}'s {san} {d1}.",
        ]
    return opts[seed % len(opts)]


def verify_row(row: dict, mode: str, board: chess.Board, move: chess.Move | None, ctx: dict) -> None:
    text = row["messages"][2]["content"]
    assert text and "\n" not in text, "empty or multiline"
    low = text.lower()
    if mode == "hint":
        assert board.is_check() and sum(ctx["evasions"].values()) == board.legal_moves.count() >= 2
        assert all(c in text for c in ctx["checking"]), f"missing checker in {text}"
        # Zero legal SAN move leakage!
        for m in board.legal_moves:
            san = board.san(m)
            assert not re.search(r"(?<!\w)" + re.escape(san) + r"(?!\w)", text), f"leaked {san} in {text}"
        evas = ctx["evasions"]
        if not evas.get("block"):
            assert "cannot be blocked" in low or "cannot block" in low or "block" not in low
        if not evas.get("capture"):
            assert "captur" not in low
        if not evas.get("king"):
            assert "no escape square" in low or "king" not in low
    elif mode == "analyst":
        for o in ctx["options"]:
            assert o["san"] in text, f"missing option {o['san']}"
        assert any(w in low for w in ("close", "narrow", "competitive", "small", "neither")), f"missing closeness: {text}"
    else:
        assert move is not None
        assert board.san(move) in text, f"missing played move {board.san(move)}"
        if mode == "commentator":
            assert ctx["side"] in text, f"missing side in commentator: {text}"
            assert len(text.split()) <= 38, f"commentator too long: {text}"


def build_release_v2() -> dict:
    # 1. Freeze exclusions: tactical dev21, external50/starter, AND strategic_dev_100
    from .splits import STARTER, external
    ext_sets, _, _ = external(STARTER)
    eval_protected = set.union(*ext_sets.values())
    for path in (OUT / "colab_bundle_v1/dev_eval_21.jsonl", SDEV_DIR / "dev_100.jsonl"):
        for r in read_jl(path):
            eval_protected.update(["game:" + r["group"], "fen:" + r["position"]])
    denied = blocked() | eval_protected

    old_tactical = [r for _, r, _ in corpus()]
    assert len(old_tactical) == 200
    used_games = {r["group"] for r in old_tactical}
    used_pos = {r["position"] for r in old_tactical}
    for r in old_tactical:
        assert "game:" + r["group"] not in eval_protected and "fen:" + r["position"] not in eval_protected

    games = json.loads((ROOT / "games.json").read_bytes())
    ev_cache = {}
    for g in games:
        p = ROOT / "evidence" / (g["game"] + ".json")
        if p.exists():
            ev_cache[g["game"]] = json.loads(p.read_bytes())

    new_rows = []
    audit_rows = []
    mode_area_map = {
        "analyst": ["choices"],
        "hint": ["defense"],
        "teacher": ["opening", "pawns", "endgame"],
        "coach": ["positional", "strategy", "defense"],
        "commentator": ["commentary"],
    }

    # Build candidates in scarcity-first order: analyst -> hint -> commentator -> teacher -> coach
    for mode in ("analyst", "hint", "commentator", "teacher", "coach"):
        for side in ("w", "b"):
            target_n = MODE_TARGETS[mode][side]
            pool = []
            for r in games:
                gid = r["game"]
                if r["side"] != side or gid in used_games or "game:" + gid in denied or gid not in ev_cache:
                    continue
                b = chess.Board(r["fen"])
                p_key = pos(b)
                if p_key in used_pos or "fen:" + p_key in denied:
                    continue
                e = ev_cache[gid]
                if e["fen"] != r["fen"]:
                    continue
                if mode == "analyst":
                    if not e.get("close") or abs(e["high"][0]["score"]["cp"]) > 220:
                        continue
                elif mode == "hint":
                    if not (b.is_check() and b.legal_moves.count() >= 2):
                        continue
                else:
                    if r["area"] not in mode_area_map[mode]:
                        continue

                prompt_obj = make_strategic_prompt(r, mode, e)
                if not prompt_obj:
                    continue
                msgs = prompt_obj["messages"]
                ctx = json.loads(msgs[1]["content"])
                sd = seed_for(gid)
                m = None if mode in ("analyst", "hint") else b.parse_uci(r["moves"][r["ply"]])
                if mode == "hint":
                    ans = build_hint_answer(b, ctx, sd)
                elif mode == "analyst":
                    ans = build_analyst_answer(b, ctx, e, sd)
                else:
                    f = features(b, m)
                    if f["mate"]:
                        continue
                    if mode == "teacher":
                        ans = build_teacher_answer(b, m, f, ctx, r["area"], sd)
                    elif mode == "coach":
                        ans = build_coach_answer(b, m, f, ctx, r["area"], sd)
                    else:
                        ans = build_commentator_answer(b, m, f, sd)
                if not ans:
                    continue
                row = dict(
                    group=gid,
                    position=p_key,
                    messages=[
                        msgs[0],
                        msgs[1],
                        dict(role="assistant", content=ans),
                    ],
                )
                try:
                    verify_row(row, mode, b, m, ctx)
                except AssertionError:
                    continue
                # Score diversity key so we balance areas, rating bands, and features
                div_key = (
                    ",".join(sorted(ctx["evasions"])) if mode == "hint" else r["area"]
                )
                pool.append((r, row, div_key, ctx))

            assert len(pool) >= target_n, f"Shortfall for {mode}/{side}: {len(pool)} < {target_n}"
            band_cnt = Counter()
            area_cnt = Counter()
            div_cnt = Counter()
            # Deterministic greedy balanced selection across area + rating band + feature diversity
            for _ in range(target_n):
                pick = min(
                    pool,
                    key=lambda item: (
                        area_cnt[item[0]["area"]],
                        band_cnt[item[0]["band"]],
                        div_cnt[item[2]],
                        hashlib.sha256((mode + item[0]["game"]).encode()).hexdigest(),
                    ),
                )
                pool.remove(pick)
                r, row, div_key, ctx = pick
                if r["game"] in used_games or row["position"] in used_pos:
                    continue
                used_games.add(r["game"])
                used_pos.add(row["position"])
                band_cnt[r["band"]] += 1
                area_cnt[r["area"]] += 1
                div_cnt[div_key] += 1
                new_rows.append(row)
                audit_rows.append(
                    dict(
                        index=200 + len(new_rows) - 1,
                        game=r["game"],
                        ply=r["ply"],
                        mode=mode,
                        area=r["area"],
                        side=side,
                        band=r["band"],
                        div_key=div_key,
                        target_sha256=hashlib.sha256(row["messages"][2]["content"].encode()).hexdigest(),
                    )
                )

    all_rows = old_tactical + new_rows
    assert len(all_rows) == 1100, f"Expected 1100, got {len(all_rows)}"
    assert len({r["group"] for r in all_rows}) == 1100
    assert len({r["position"] for r in all_rows}) == 1100
    side_counts = Counter(r["position"].split()[1] for r in all_rows)
    assert side_counts == {"w": 550, "b": 550}, f"Side imbalance: {side_counts}"

    # Verify zero overlap with any protected eval/holdout set
    for r in all_rows:
        assert "game:" + r["group"] not in eval_protected, f"Leak game: {r['group']}"
        assert "fen:" + r["position"] not in eval_protected, f"Leak fen: {r['position']}"

    DEST.mkdir(parents=True, exist_ok=True)
    train_path = DEST / "train_v2.jsonl"
    dump_jsonl(train_path, all_rows)
    dump_jsonl(DEST / "audit_v2.jsonl", audit_rows)

    manifest = dict(
        release="release_v2",
        count=len(all_rows),
        tactical_count=200,
        strategic_count=len(new_rows),
        modes=dict(Counter(a["mode"] for a in audit_rows)),
        areas=dict(Counter(a["area"] for a in audit_rows)),
        bands=dict(Counter(a["band"] for a in audit_rows)),
        sides=dict(white=side_counts["w"], black=side_counts["b"]),
        sha256=sha256_file(train_path),
        old_tactical_sha256=sha256_file(DATA / "training_candidates.jsonl"),
        strategic_dev_excluded_sha256=sha256_file(SDEV_DIR / "dev_100.jsonl"),
        disjoint_verified=True,
        training_started=False,
    )
    save(DEST / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    build_release_v2()
