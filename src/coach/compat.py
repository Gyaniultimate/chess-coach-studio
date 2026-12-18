from ..starter_helpers import board_for, tier, gap
def describe(a):
    if "cp" in a:
        return f"{a['cp'] / 100:+.2f}"
    return ("M" if a["mate"] > 0 else "−M") + str(abs(a["mate"]))


def measured(rec):
    hi = rec["high"]
    c = rec["contrast"]
    p = rec["parent"]
    valid = not rec["issues"]
    d = {
        "sharpness_cp": None,
        "choice_cp": None,
        "previous_cp": None,
        "band": "uncertain",
        "side": "White" if board_for(rec["source"]).turn else "Black",
    }
    if valid and len(hi) == 1:
        d["band"] = "only legal move"
    if valid and len(hi) > 1:
        d.update(
            sharpness_cp=gap(hi[0]["score"], hi[1]["score"]),
            band=tier(hi[0]["score"], hi[1]["score"]),
        )
    if valid and c and c["reliable"]:
        d["choice_cp"] = gap(c["chosen"][1]["score"], c["other"][1]["score"])
    if valid and p and p["stable"]:
        d["previous_cp"] = gap(p["searches"][3]["score"], p["searches"][1]["score"])
    return d

