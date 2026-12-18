"""Compile the student sheet from legal events. No theme detectors, annotations or FEN."""

import chess

from .compat import board_for, describe, measured


def unit(board, sq):
    return board.piece_at(sq).symbol().upper() + chess.square_name(sq)


def material(b, side):
    values = [0, 1, 3, 3, 5, 9, 0]
    return [
        sum(
            values[p.piece_type] * (1 if p.color == side else -1)
            for p in b.piece_map().values()
        ),
        "".join("W" if c else "B" for c in [True, False] if b.pieces(chess.QUEEN, c))
        or "-",
    ]


def relations(board):
    return {(unit(board, sq), unit(board, dst), "protects" if pc.color == board.color_at(dst) else "attacks")
            for sq, pc in board.piece_map().items()
            for dst in board.attacks(sq) if board.piece_at(dst)}


def facts_line(b, us, prefix):
    b = b.copy()
    root = b.turn
    res = []
    for idx, u in enumerate(us):
        if b.is_game_over():
            raise ValueError("Line continued beyond game end")
        m = b.parse_uci(u)
        if not b.is_legal(m):
            raise ValueError("Illegal PV move " + u)
        dst = m.to_square
        active = b.turn
        captured = chess.PAWN if b.is_en_passant(m) else b.piece_type_at(dst)
        e = {
            "id": prefix + str(idx + 1),
            "san": b.san(m),
            "from": unit(b, m.from_square),
            "to": chess.square_name(dst),
            "side": "W" if active else "B",
            "before": b.legal_moves.count(),
            "capture": chess.piece_symbol(captured).upper() if captured else None,
        }
        if b.is_en_passant(m):
            e["captured_square"] = chess.square_name(dst + (-8 if b.turn else 8))
        old = relations(b)
        rook = None
        if b.is_castling(m):
            rank = "1" if active else "8"
            rook = ("h"+rank+"f"+rank if b.is_kingside_castling(m) else "a"+rank+"d"+rank)
        e.update(branch=prefix, uci=u, piece=e["from"][0], origin=e["from"][1:],
                 capture_square=e.get("captured_square", e["to"] if captured else None),
                 promotion=chess.piece_symbol(m.promotion).upper() if m.promotion else None,
                 rook=rook, pre_fen=b.fen(), material_before=material(b, root))
        b.push(m)
        new = relations(b)
        e.update(stalemate=b.is_stalemate(), opponent_king=unit(b, b.king(b.turn)),
                 gained=sorted(new-old), lost=sorted(old-new),
                 opened=[edge for edge in sorted(new-old) if edge[0][0] in "BRQ"
                         and edge[0][1:] != e["to"] and not rook],
                 removed_defenses=[edge for edge in sorted(old-new) if edge[2]=="protects"])
        e["checkers"] = [unit(b, sq) for sq in b.checkers()]
        e["king"] = unit(b, b.king(b.turn)) if e["checkers"] else ""
        e["targets"] = [
            unit(b, sq)
            for sq in b.attacks(dst) & b.occupied_co[b.turn]
            if b.piece_type_at(sq) != chess.KING
        ]
        e["support"] = [unit(b, sq) for sq in b.attackers(active, dst)]
        e["attack"] = [unit(b, sq) for sq in b.attackers(b.turn, dst)]
        legal = list(b.legal_moves)
        e["can_take"] = [
            unit(b, p.from_square)
            for p in legal
            if b.is_capture(p) and p.to_square == dst
        ]
        if b.has_legal_en_passant():
            for p in legal:
                if b.is_en_passant(p) and p.to_square + (-8 if b.turn else 8) == dst:
                    e["can_take"].append(unit(b, p.from_square))
        e["replies"] = len(legal)
        e["flights"] = sum(
            p.from_square == b.king(b.turn) and not b.is_castling(p) for p in legal
        )
        e["king_flights"] = [p.uci() for p in legal if p.from_square == b.king(b.turn)
                             and not b.is_castling(p)]
        e["mate"] = b.is_checkmate()
        e["evasions"] = (
            [b.san(m) for m in legal] if e["checkers"] and len(legal) <= 3 else []
        )
        e["mat"] = material(b, root)
        e["fen"] = b.fen()
        res.append(e)
    return res


def events(rec):
    b = board_for(rec["source"])
    a = rec["high"][0]["pv"][: rec["plies"]]
    branches = {"A": facts_line(b, a, "A")}
    if len(rec["high"]) > 1:
        branches["B"] = facts_line(b, rec["high"][1]["pv"][:3], "B")
    c = rec["contrast"]
    if c and c["reliable"]:
        if c["chosen"][1]["pv"][0] != a[0]:
            raise ValueError("Inconsistent contrast root")
        branches["C"] = facts_line(b, c["other"][1]["pv"][:3], "C")
    return branches


def brief(e):
    name = e["id"] + " " + e["from"] + " " + e["san"]
    if e["capture"]:
        name += (
            " takes "
            + e["capture"]
            + (" on " + e["captured_square"] if "captured_square" in e else "")
        )
    if e["before"] == 1:
        name += " only"
    if e["mate"]:
        name += " mate"
    return name


def geometry(e):
    parts = [brief(e)]
    for key, alias in (
        ("checkers", "check"),
        ("targets", "hits"),
        ("support", "support"),
        ("attack", "enemy"),
        ("can_take", "legalTake"),
    ):
        if e[key]:
            parts.append(
                alias
                + "="
                + ",".join(e[key])
                + (">" + e["king"] if key == "checkers" else "")
            )
    if not e["can_take"]:
        parts.append("legalTake=-")
    parts.append(
        f"checks/replies/flights={len(e['checkers'])}/{e['replies']}/{e['flights']}"
    )
    if e["evasions"]:
        parts.append("options=" + ",".join(e["evasions"]))
    return " ".join(parts)


def sheet(rec):
    ev = events(rec)
    metrics = measured(rec)
    b = board_for(rec["source"])
    a = ev["A"]
    frames = {"start": material(b, b.turn)}
    if len(a) >= 5:
        # Milestone prioritizes constrained replies, checks and material changes.
        middle = max(
            range(1, len(a) - 1),
            key=lambda i: (
                4 * (a[i]["replies"] == 1)
                + 3 * bool(a[i]["checkers"])
                + 2 * bool(a[i]["targets"])
                + bool(a[i]["capture"]),
                -abs(i - len(a) // 2),
            ),
        )
        frames[a[middle]["id"]] = a[middle]["mat"]
    frames[a[-1]["id"]] = a[-1]["mat"]
    result = {
        "turn": metrics["side"],
        "balance_and_queens": frames,
        "top_gap": metrics["band"],
        "A": [geometry(e) for e in a],
    }
    if "B" in ev:
        result["B"] = [brief(e) for e in ev["B"]]
    if "C" in ev:
        c = rec["contrast"]
        result["comparison"] = c["origin"]
        result["C"] = [brief(e) for e in ev["C"]]
        d = metrics["choice_cp"]
        result["C_vs_A"] = (
            ("worse" if d >= 30 else "similar")
            if d is not None
            else "check mate status"
        )
    if rec.get("null"):
        t = b.copy()
        t.push(chess.Move.null())
        u = rec["null"][0]
        result["if_pass_hypothetical"] = t.san(t.parse_uci(u))
    if not rec["issues"]:
        result["scores_for_mover"] = {
            chr(65 + k): describe(x["score"]) for k, x in enumerate(rec["high"])
        }
        if metrics["sharpness_cp"] is not None:
            result["top_gap_cp"] = metrics["sharpness_cp"]
    return result


def header(rec):
    m = measured(rec)
    s = sheet(rec)
    rows = ["All scores for " + m["side"] + "."]
    if rec["issues"]:
        return "Reanalyse before explaining. " + ", ".join(rec["issues"]) + "."
    ev = events(rec)
    for name in ("A", "B"):
        if name in ev:
            rows.append(
                name
                + "  "
                + " ".join(x["san"] for x in ev[name])
                + "  ["
                + s["scores_for_mover"][name]
                + "]"
            )
    if m["sharpness_cp"] is not None:
        rows.append(f"Top two gap {m['sharpness_cp'] / 100:.2f} ({m['band']}).")
    if "C" in ev:
        c = rec["contrast"]
        rows.append(
            "C  " + " ".join(x["san"] for x in ev["C"]) + " (" + c["origin"] + ")"
        )
        x, y = [describe(c[key][1]["score"]) for key in ("chosen", "other")]
        d = m["choice_cp"]
        rows.append(
            f"Matched searches {x} vs {y}"
            + (f", difference {d / 100:+.2f}." if d is not None else ".")
        )
    if m["previous_cp"] is not None:
        p = rec["parent"]
        q = p["searches"]
        rows.append(
            f"Previous move {p['played']} changed {describe(q[1]['score'])} to {describe(q[3]['score'])} ({m['previous_cp'] / 100:+.2f})."
        )
    return "\n".join(rows)

