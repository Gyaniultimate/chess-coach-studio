"""Run move-by-move Stockfish 19 + local Ollama commentary on any PGN game.

Usage from project root:
    .\\venv\\Scripts\\python.exe -B -m src.commentate_pgn data/gukesh_sindarov_wcc2026_g6.pgn --model chess-coach-qwen35:v2
"""

import argparse
import io
import json
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from .analysis import OPTIONS
from .iterations import search
from .pgn_input import parse
from .strategic_live import STRATEGIC_MODES, coach_strategic
from .test_stockfish import engine_path, pack
from .web_app import classify_move, score_display


def commentate_pgn(
    pgn_path: Path,
    model: str = "chess-coach-qwen35:v2",
    mode: str = "broadcast",
    nodes: int = 70000,
    out_md: Path | None = None,
) -> dict:
    game = parse(pgn_path.read_text(encoding="utf-8-sig"))
    if game is None:
        raise ValueError(f"Could not parse PGN: {pgn_path}")

    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path()), timeout=60)
    engine.configure(OPTIONS)
    board = game.board()
    rows = []
    fallbacks = 0
    total_sec = 0.0

    try:
        for ply, move in enumerate(game.mainline_moves(), start=1):
            if move not in board.legal_moves:
                raise ValueError(f"Illegal move at ply {ply}: {move}")
            mover = "White" if board.turn else "Black"
            move_no = board.fullmove_number
            san = board.san(move)
            label_no = f"{move_no}." if board.turn else f"{move_no}..."

            best_info = search(engine, board, nodes, 1, None)[0]
            best_packed = pack(best_info, board, board.turn)
            if best_packed["pv"][0] == move.uci():
                played_packed = best_packed
            else:
                played_info = search(engine, board, nodes, 1, move)[0]
                played_packed = pack(played_info, board, board.turn)

            grade = classify_move(
                best_packed["score"],
                played_packed["score"],
                best_packed["pv"][0] == move.uci(),
            )
            eval_disp = score_display(played_packed["score"], pov_white=board.turn)["label"]
            best_san = board.san(board.parse_uci(best_packed["pv"][0]))

            alt_packed = None
            if mode == "analyst":
                k = min(2, board.legal_moves.count())
                top2 = search(engine, board, nodes, k, None)
                if len(top2) >= 2:
                    alt_packed = pack(top2[1], board, board.turn)

            if mode == "broadcast":
                use_mode = "coach" if grade["loss_cp"] >= 45 else "commentator"
            else:
                use_mode = mode

            res = coach_strategic(
                use_mode,
                board,
                model,
                move=move,
                best_packed=best_packed,
                played_packed=played_packed,
                alt_packed=alt_packed,
                call_model=True,
            )
            if res["fallback"]:
                fallbacks += 1
            total_sec += res["seconds"]

            row = {
                "ply": ply,
                "move_label": f"{label_no} {san}",
                "side": mover,
                "grade": grade["label"],
                "loss_cp": grade["loss_cp"],
                "best_san": best_san,
                "eval_white": eval_disp,
                "style": use_mode,
                "fallback": res["fallback"],
                "errors": res["errors"], "context": res.get("context"), "verification": res.get("verification"),
                "seconds": res["seconds"],
                "text": res["text"],
            }
            rows.append(row)
            tag = " [fallback]" if res["fallback"] else ""
            best_note = f" (best: {best_san})" if best_san != san and grade["loss_cp"] >= 45 else ""
            print(
                f"{row['move_label']:10s} | {eval_disp:>6s} | {grade['label']:10s}{best_note} "
                f"| {use_mode:11s} {res['seconds']:4.2f}s{tag}\n  {res['text']}",
                flush=True,
            )
            board.push(move)
    finally:
        engine.quit()

    summary = {
        "headers": dict(game.headers),
        "model": model,
        "mode": mode,
        "plies": len(rows),
        "llm_direct": len(rows) - fallbacks,
        "fallbacks": fallbacks,
        "total_model_seconds": round(total_sec, 2),
        "avg_seconds": round(total_sec / max(1, len(rows)), 2),
        "moves": rows,
    }
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        h = game.headers
        lines = [
            f"# {h.get('White', 'White')} vs. {h.get('Black', 'Black')} — {h.get('Event', 'Game')} (Round {h.get('Round', '?')})",
            f"**Result:** `{h.get('Result', '*')}` | **Model:** `{model}` | **Mode:** `{mode}` | **Direct LLM:** `{summary['llm_direct']}/{summary['plies']}` | **Verified Fallbacks:** `{fallbacks}` | **Avg Latency:** `{summary['avg_seconds']}s`",
            "",
        ]
        for r in rows:
            best_str = f" *(Stockfish preferred `{r['best_san']}`)*" if r["best_san"] != r["move_label"].split()[-1] and r["loss_cp"] >= 45 else ""
            fb_str = " *(safeguard fallback)*" if r["fallback"] else ""
            lines.append(f"- **`{r['move_label']}`** (`{r['eval_white']}`, {r['grade']}, *{r['style']}*{fb_str}){best_str}: {r['text']}")
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out_md.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Commentate any PGN game move-by-move with Stockfish + local Chess Coach")
    p.add_argument("pgn", help="Path to PGN file")
    p.add_argument("--model", default="chess-coach-qwen35:v2")
    p.add_argument("--mode", choices=("broadcast", *STRATEGIC_MODES), default="broadcast")
    p.add_argument("--nodes", type=int, default=70000)
    p.add_argument("--out", default="")
    args = p.parse_args()
    out_md = Path(args.out) if args.out else None
    commentate_pgn(Path(args.pgn), model=args.model, mode=args.mode, nodes=args.nodes, out_md=out_md)


if __name__ == "__main__":
    main()
