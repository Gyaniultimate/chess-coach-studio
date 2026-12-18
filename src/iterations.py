"""Read individual UCI updates without carrying flags over between depths."""
from threading import Timer

import chess.engine


def bounded(info):
    return bool(info.get("upperbound") or info.get("lowerbound"))


def select_iteration(events, k):
    batch, latest, exact = [], None, None
    last, seen_bounds = {}, set()
    for info in events:
        if "score" not in info or not info.get("pv") or not info.get("depth"):
            continue
        rank = info.get("multipv", 1)
        last[rank] = info
        if bounded(info):
            seen_bounds.add(rank)
        if rank == 1:
            batch = []
        if rank != len(batch)+1 or (batch and info["depth"] != batch[0]["depth"]):
            batch = []
            continue
        batch.append(info)
        if len(batch) != k or len({line["pv"][0] for line in batch}) != k:
            continue
        latest = batch.copy()
        if not any(map(bounded, batch)):
            exact = latest
    if not latest:
        raise ValueError("No complete same-depth iteration")
    selected = exact or latest
    # Never present a stale ranking or a much shallower estimate as current.
    final_depth = max(item["depth"] for item in last.values())
    if (final_depth - selected[0]["depth"] > 1 or
            any(last[i]["pv"][0] != line["pv"][0] for i, line in enumerate(selected, 1))):
        selected = latest
    result = []
    for i, line in enumerate(selected, 1):
        tail = last[i]
        uncertain = (final_depth - line["depth"] > 1 or tail["pv"][0] != line["pv"][0])
        result.append(dict(line, iteration=dict(
            earlier_bound=i in seen_bounds and not bounded(tail),
            final_bound=bounded(tail), final_depth=tail["depth"],
            final_nodes=tail.get("nodes"), incomplete=uncertain)))
    return result


def search(engine, board, budget, k, move):
    with engine.analysis(board, chess.engine.Limit(nodes=budget), game=object(),
                         multipv=k, root_moves=[move] if move else None) as stream:
        timer = Timer(120, stream.stop)
        timer.start()
        try:
            infos = select_iteration(stream, k)
            best = stream.wait().move
            if not timer.is_alive():
                raise TimeoutError("Stockfish node search timed out")
            if best != infos[0]["pv"][0]:
                infos[0]["iteration"]["incomplete"] = True
            return infos
        finally:
            timer.cancel()
