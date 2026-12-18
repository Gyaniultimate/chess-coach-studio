"""Local structured output for Ollama or llama.cpp. No remote endpoints."""

import json
import time
import urllib.error
import urllib.request

from .facts import events, sheet

MODEL = "qwen3.5:9b"

SYSTEM = """You are a chess teacher. Explain the turning point to the player. Use the exact facts and name the pieces.
Return forcing_mechanism as ordered A IDs and blunder_contrast as ordered C IDs. The pattern is a short concept. Write commentary as 3 or 4 sentences, one per string. Use literal move placeholders with braces. Do not copy an event list.
1. Describe the tempting move {C1} and what the opponent does with {C2} if available. If options are similar, say so.
2. Explain WHY {A1} works, naming the relevant piece or square and the reply.
3. Connect a later threat or capture to the outcome. Include the last capture in A. Only say mate if an event says CHECKMATE.
No invented moves, scores or line names. No raw move notation. Only a sole legal reply is forced. The reply count is for the position AFTER the move.
"""


def teaching_input(record):
    ev = events(record)
    f = sheet(record)
    names = {
        "P": "pawn",
        "R": "rook",
        "B": "bishop",
        "N": "knight",
        "Q": "queen",
        "K": "king",
    }

    def unit(s):
        return names[s[0]] + " on " + s[1:]

    def sentence(e, detailed):
        t = (
            "{"
            + e["id"]
            + "} "
            + ("White" if e["side"] == "W" else "Black")
            + " "
            + unit(e["from"])
        )
        if "captured_square" in e:
            t += " to " + e["to"] + " takes pawn en passant on " + e["captured_square"]
        else:
            t += (
                " takes " + names[e["capture"]] + " on " if e["capture"] else " to "
            ) + e["to"]
        if "=" in e["san"]:
            t += " promotes to " + names[e["san"].split("=")[1][0]]
        if e["before"] == 1:
            t += " (only legal reply)"
        if e["mate"]:
            t += " CHECKMATE"
        elif e["checkers"]:
            t += (
                " check by "
                + ", ".join(unit(u) for u in e["checkers"])
                + " against "
                + unit(e["king"])
            )
        if detailed:
            if e["targets"]:
                t += ". Attacks " + ", ".join(unit(u) for u in e["targets"])
            if e["support"]:
                t += ". Supported by " + ", ".join(unit(u) for u in e["support"])
            if e["attack"]:
                t += ". Enemy control " + ",".join(e["attack"])
            t += ". Legal captures of mover: " + (
                ", ".join(unit(u) for u in e["can_take"]) or "none"
            )
            t += f". Counts (checks,legal replies,king moves) {len(e['checkers'])}/{e['replies']}/{e['flights']}"
        return t

    # Render the same board facts as words. The raw null probe stays outside prose.
    out = {
        "player": f["turn"],
        "recommended": [sentence(x, True) for x in ev["A"]],
        "material for player and sides with queens": f["balance_and_queens"],
        "runner_up": f.get("B", []),
        "top_gap": f["top_gap"],
        "evaluation_for_player": f.get("scores_for_mover", {}),
    }
    if "C" in ev:
        out["alternative"] = [sentence(x, False) for x in ev["C"]]
        out["relative_to_A"] = f["C_vs_A"]
        links = []
        for a in ev["A"]:
            for c in ev["C"]:
                if a["side"] != c["side"]:
                    continue
                if a["fen"].split()[:4] == c["fen"].split()[:4]:
                    links.append(
                        a["id"] + " and " + c["id"] + " lead to the identical board."
                    )
                if (
                    a["from"],
                    a["to"],
                    a["san"].split("=")[-1][:1] if "=" in a["san"] else None,
                ) == (
                    c["from"],
                    c["to"],
                    c["san"].split("=")[-1][:1] if "=" in c["san"] else None,
                ):
                    links.append(
                        "Same piece and move at "
                        + a["id"]
                        + " and "
                        + c["id"]
                        + ". Compare the replies."
                    )
                if (
                    c["id"] == "C1"
                    and a["id"] == "A1"
                    and len(ev["C"]) > 1
                    and a["capture"]
                    and a["capture"] + a["to"] == ev["C"][1]["from"]
                ):
                    links.append(
                        "A1 captures the "
                        + unit(ev["C"][1]["from"])
                        + " that plays C2."
                    )
        if links:
            out["shared_events"] = links
        if len(ev["C"]) > 1 and not ev["C"][1]["capture"]:
            out["C2_reminder"] = "C2 is not a capture."
        last = ev["A"][-1]
        out["end_of_A"] = (
            "CHECKMATE" if last["mate"] else "No mate in the displayed line."
        )
        if "cp" in record["high"][0]["score"]:
            val = record["high"][0]["score"]["cp"]
            out["player_status"] = (
                "worse"
                if val < -100
                else "better"
                if val > 100
                else "no large advantage"
            )
    return out


def shape(record):
    ev = events(record)

    def links(label):
        ids = [x["id"] for x in ev.get(label, [])]
        return {
            "type": "array",
            "items": {"type": "string", "enum": ids} if ids else {"type": "string"},
            "minItems": 1 if ids else 0,
            "maxItems": len(ids),
        }

    props = {
        "forcing_mechanism": links("A"),
        "pattern": {"type": "string", "minLength": 2, "maxLength": 82},
        "blunder_contrast": links("C"),
        "commentary": {
            "type": "array",
            "minItems": 3,
            "maxItems": 4,
            "items": {"type": "string", "maxLength": 280},
        },
    }
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def messages(record):
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": json.dumps(teaching_input(record), separators=(",", ":")),
        },
    ]


def generate(record, backend="ollama", model=MODEL, port=None, feedback=None):
    if record["issues"]:
        raise ValueError(
            "Uncertain engine line. Increase the budget before generating."
        )
    history = messages(record)
    if feedback:
        history.append({"role": "assistant", "content": feedback["raw"][:2400]})
        history.append(
            {
                "role": "user",
                "content": "Please rewrite the answer. Correct these issues: "
                + ", ".join(feedback["errors"])[:700],
            }
        )
    schema = shape(record)
    if backend == "ollama":
        url = f"http://127.0.0.1:{int(port or 11434)}/api/chat"
        payload = {
            "model": model,
            "messages": history,
            "think": False,
            "format": schema,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 29,
                "num_ctx": 4096,
                "num_predict": 420,
            },
        }
    elif backend == "llamacpp":
        url = f"http://127.0.0.1:{int(port or 18435)}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": history,
            "temperature": 0,
            "seed": 29,
            "stream": False,
            "max_tokens": 420,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "coach", "strict": True, "schema": schema},
            },
        }
    else:
        raise ValueError("Unknown backend")
    start = time.perf_counter()
    request = urllib.request.Request(
        url, json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        request, timeout=900
    ) as f:
        result = json.load(f)
    if backend == "ollama":
        text = result["message"]["content"]
        nt = result.get("prompt_eval_count")
        no = result.get("eval_count")
    else:
        text = result["choices"][0]["message"]["content"]
        nt = result["usage"]["prompt_tokens"]
        no = result["usage"]["completion_tokens"]
    return {
        "raw": text,
        "input_tokens": nt,
        "output_tokens": no,
        "seconds": round(time.perf_counter() - start, 2),
    }

