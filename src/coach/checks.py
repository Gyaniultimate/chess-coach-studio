"""Structural checks and conservative rejection. Human review still decides meaning."""

import json
import re

import chess
from jsonschema import Draft202012Validator

from .facts import events, header, sheet
from .generate import shape

SLOT = re.compile(r"\{([AC]\d+)\}")
SQUARE = re.compile(r"\b[a-h][1-8]\b", re.IGNORECASE)
MATE = re.compile(r"\b(?:mate[ds]?|checkmate[ds]?|mating|smothered)\b", re.IGNORECASE)
PIECE = {
    "pawn": "P",
    "knight": "N",
    "bishop": "B",
    "rook": "R",
    "queen": "Q",
    "king": "K",
}
ONLY = re.compile(
    r"\b(?:forced|only legal|only reply|has to|must|forces)\b", re.IGNORECASE
)
ALGB = re.compile(
    r"\b(?:[KQRBN][a-h1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8]|[a-h][1-8]=[QRBN]|O-O(?:-O)?)"
)


def bishop_color(s):
    x = chess.parse_square(s)
    return "light" if (chess.square_file(x) + chess.square_rank(x)) % 2 else "dark"


def anchor(e):
    refs = [
        e["from"],
        e["king"],
        *e["checkers"],
        *e["targets"],
        *e["support"],
        *e["attack"],
        *e["can_take"],
    ]
    refs = [s for s in refs if s]
    promoting = e["san"].split("=")[1][0] if "=" in e["san"] else e["from"][0]
    refs.append(promoting + e["to"])
    if e["capture"]:
        # En passant captures a pawn on an adjoining file, not the landing square.
        if e["capture"] != "P" or e.get("captured_square", e["to"]) == e["to"]:
            refs.append(e["capture"] + e["to"])
        else:
            refs.append(e["capture"] + e["captured_square"])
    return refs


def parse_answer(raw):
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def verify(r, raw):
    if r["issues"]:
        return ["unresolved engine search"]
    try:
        answer = parse_answer(raw)
    except (ValueError, TypeError):
        return ["invalid JSON"]
    if next(Draft202012Validator(shape(r)).iter_errors(answer), None) is not None:
        return ["wrong JSON structure, count or event ID"]
    ev = events(r)
    all_e = {x["id"]: x for k in ("A", "C") for x in ev.get(k, [])}
    refs = answer["forcing_mechanism"] + answer["blunder_contrast"]
    words = answer["commentary"]
    errors = []
    if not answer["pattern"].strip():
        errors.append("empty pattern")
    if SLOT.search(answer["pattern"]):
        errors.append("give the pattern a short name without move slots")
    if not any(e["capture"] for e in ev["A"]) and re.search(
        r"\b(?:last|final) capture\b", " ".join(words), re.IGNORECASE
    ):
        errors.append("there are no captures in the recommended line")
    for key in ("forcing_mechanism", "blunder_contrast"):
        ids = answer[key]
        if ids != sorted(set(ids), key=lambda i: int(i[1:])):
            errors.append("list distinct event IDs in order")
    slots = set(SLOT.findall(" ".join(words)))
    if not slots.issubset(refs):
        errors.append("include each referenced slot in its evidence list")
    required = {"A1"}
    if ev.get("C"):
        required.update(e["id"] for e in ev["C"][:2])
    final = ev["A"][-1]
    if final["mate"]:
        required.add(final["id"])
    last_capture = next((e for e in reversed(ev["A"]) if e["capture"]), None)
    if last_capture:
        required.add(last_capture["id"])
    for typ in re.findall(
        r"\b(pawn|knight|bishop|rook|queen) sacrifice\b", answer["pattern"].lower()
    ):
        if not any(e["capture"] == PIECE[typ] for e in ev["A"][1::2]):
            errors.append("the named sacrifice is not taken in A: " + typ)
    if any(len(e["checkers"]) == 2 for e in ev["A"]) and not re.search(
        r"double[ -]check|both (?:give|deliver|check|attack)",
        " ".join(words),
        re.IGNORECASE,
    ):
        errors.append("explain the double check")
    if len(ev["A"]) >= 2 and ev["A"][0]["replies"] == 1 and "A2" not in slots:
        errors.append("include the sole legal reply {A2}")
    if len(ev["A"]) >= 3 and ev["A"][2]["checkers"] and "A3" not in slots:
        errors.append("explain the follow-up check {A3}")
    if (
        len(ev["A"]) >= 3
        and ev.get("C")
        and len(ev["C"]) >= 3
        and ev["A"][2]["fen"].split()[:4] == ev["C"][2]["fen"].split()[:4]
        and not re.search(
            r"transpos|identical|same (?:position|ending|board|result)",
            " ".join(words),
            re.IGNORECASE,
        )
    ):
        errors.append("explain that A3 and C3 reach the same position")

    for key in sorted(required - slots):
        errors.append("mention {" + key + "}")
    for line in words + [answer["pattern"]]:
        if not line.strip() or re.search(r"[\n<>]", line):
            errors.append("empty or multiline text")
        ids = SLOT.findall(line)
        text = SLOT.sub("", line)
        if re.search(r"[{}]|(?<!\w)[ABC]\d+\b|\b(?:branch|line)\s+[ABC]\b", text):
            errors.append("use move placeholders only")
        subset = (
            [all_e[i] for i in ids if i in all_e]
            if ids
            else [all_e[i] for i in refs if i in all_e]
        )
        if ALGB.search(text) or re.search(
            r"\d|[+#=]|\b(?:centipawn\w*|eval(?:uation)?|engine score)\b",
            SQUARE.sub("", text),
            re.IGNORECASE,
        ):
            errors.append("use placeholders instead of raw moves or numbers")
        units = {u for e in subset for u in anchor(e)}
        # A surviving passer need not have moved in the cited line.
        for sq in re.findall(r"\bpassed pawn on ([a-h][1-8])\b", text.lower()):
            if not ids or ids[-1] not in all_e:
                errors.append("missing position for passed pawn")
                continue
            board = chess.Board(all_e[ids[-1]]["fen"])
            side = ev["A"][0]["side"] == "W"
            target = chess.parse_square(sq)
            if target not in board.pieces(chess.PAWN, side) or any(
                abs(chess.square_file(p)-chess.square_file(target)) <= 1 and
                (chess.square_rank(p)-chess.square_rank(target)) * (1 if side else -1) > 0
                for p in board.pieces(chess.PAWN, not side)):
                errors.append("unverified passed pawn on " + sq)
            else:
                units.add("P"+sq)
        allowed = {u[1:] for u in units}
        for sq in SQUARE.findall(text.lower()):
            if sq not in allowed:
                errors.append("square lacks evidence: " + sq)
        for typ, sq in re.findall(
            r"\b(pawn|knight|bishop|rook|queen|king)\s+(?:on|at|from)\s+([a-h][1-8])\b",
            text.lower(),
        ):
            if PIECE[typ] + sq not in units:
                errors.append("unverified piece on " + sq)
        for col in re.findall(r"\b(dark|light)[ -]squared? bishop", text.lower()):
            if col not in {bishop_color(u[1:]) for u in units if u[0] == "B"}:
                errors.append("unsupported bishop colour")
        if MATE.search(text) and not any(e["mate"] for e in subset):
            errors.append("no checkmate in cited events")
        if re.search(r"\bdouble[- ]check\b", text, re.IGNORECASE) and not any(
            len(e["checkers"]) == 2 for e in subset
        ):
            errors.append("no double check in cited events")
        if re.search(
            r"\b(?:queen trade|queen exchange|queens (?:are )?(?:traded|exchanged)|trade queens|exchange queens)\b",
            text,
            re.IGNORECASE,
        ) and not any(
            sum(e["capture"] == "Q" for e in ev.get(k, [])) >= 2 for k in ("A", "C")
        ):
            errors.append("no queen exchange in either line")
        for key in ids:
            if key not in all_e:
                continue
            action = all_e[key]
            suffix = line.split("{" + key + "}", 1)[1]
            if not action["capture"] and re.match(
                r"\s+(?:takes|captures|recaptures)\b", suffix, re.IGNORECASE
            ):
                errors.append("this event is not a capture: " + key)
            if action["capture"] and not action["mate"]:
                named = re.match(
                    r"\s+(?:takes|captures|recaptures) (?:the |a |an )?(pawn|queen|rook|bishop|knight)\b",
                    suffix,
                    re.IGNORECASE,
                )
                if named and PIECE[named.group(1).lower()] != action["capture"]:
                    errors.append("wrong capture at " + key)
        if re.search(
            r"\{A\d+\},? (?:the )?reply \{C|\{C\d+\},? (?:the )?reply \{A",
            line,
            re.IGNORECASE,
        ):
            errors.append("replies must stay in their own line")
        if ONLY.search(text) and not any(
            e["before"] == 1 or e["replies"] == 1 for e in subset
        ):
            errors.append("avoid claiming an only move without legal evidence")
    if any(e["capture"] for e in ev["A"]) and not re.search(
        r"\b(?:pawn|knight|bishop|rook|queen|king|piece)s?\b",
        " ".join(words),
        re.IGNORECASE,
    ):
        errors.append("name the pieces that make the capture matter")
    top = r["high"][0]["score"]
    if (top.get("cp", 0) < -100 or top.get("mate", 0) < 0) and re.search(
        r"\b(?:winning sequence|winning line|winning advantage|favo[u]?rable for "
        + sheet(r)["turn"]
        + r"|decisive win)\b",
        " ".join(words),
        re.IGNORECASE,
    ):
        errors.append("the recommended line still leaves the starting player worse")
    if sheet(r).get("C_vs_A") == "similar" and re.search(
        r"\b(?:blunder|disaster|loses|losing move)\b", " ".join(words), re.IGNORECASE
    ):
        errors.append("similar comparison scores cannot support a blunder label")
    return list(dict.fromkeys(errors))


def render(r, answer):
    errors = verify(r, answer)
    if errors:
        raise ValueError(", ".join(errors))
    answer = parse_answer(answer)
    mapping = {e["id"]: e["san"] for line in events(r).values() for e in line}
    return " ".join(
        SLOT.sub(lambda o: mapping[o.group(1)], s) for s in answer["commentary"]
    )


def result(r, answer):
    errors = verify(r, answer)
    return {
        "checks_passed": not errors,
        "errors": errors,
        "display": header(r)
        + (
            "\n\n" + render(r, answer)
            if not errors
            else "\nNo verified model commentary. Review the lines above."
        ),
    }


