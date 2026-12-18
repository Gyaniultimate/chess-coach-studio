"""Verify the saved corpus independently and render a local lesson index."""
from collections import Counter
from html import escape
import hashlib
import json
import chess
from .expand import ROOT, THEMES
from .lessons200 import BASE
from .review import read
from .splits import OUT, STARTER, external, local_keys
from .puzzle_validation import validate, check
from .test_stockfish import save

def verify():
    folder=ROOT/"release_v1"
    path=folder/"training_candidates.jsonl"
    meta=json.loads((folder/"manifest.json").read_bytes())
    check(hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha256"],"hash mismatch")
    rows=read(path)
    logs=read(folder/"audit.jsonl")
    frames=read(folder/"facts.jsonl")
    old=read(BASE/"training_candidates.jsonl")
    check(len(rows)==len(logs)==len(frames)==200 and all(r in rows for r in old),"base or total")
    check(len({r["group"] for r in rows})==len({r["position"] for r in rows})==200,"duplicates")
    split=json.loads((OUT/"split_42/manifest.json").read_bytes())
    sets,_,_=external(STARTER)
    banned=set.union(*sets.values())
    source=validate()[0]
    for r in source:
        if r["puzzle_id"] not in split["train"]:
            banned.update(local_keys(r))
    lookup={r["puzzle_id"]:r for r in source}
    for group in json.loads((ROOT/"pool.json").read_bytes()).values():
        for r in group:
            lookup[r["puzzle_id"]]=r
    total=0
    themes=Counter()
    initial_ids={r["uid"] for r in read(BASE/"audit.jsonl")}
    lessons=[]
    for row,log,frame in zip(rows,logs,frames,strict=True):
        uid=log["uid"]
        puzzle=lookup[uid]
        check(uid==frame["uid"] and puzzle["game_id"]==row["group"]==log["game"],uid)
        check(not local_keys(puzzle)&banned and uid not in split["dev"],"split leak")
        check(row["position"]==" ".join(puzzle["fen"].split()[:4]),uid)
        theme=log["primary_theme"]
        check(theme in puzzle["all_themes"],"tag")
        themes[theme]+=1
        check(set(row)=={"group","position","messages"},"metadata")
        messages=row["messages"]
        check([m["role"] for m in messages]==["system","user","assistant"],"roles")
        sheet=json.loads(messages[1]["content"])
        check(not set(sheet)&{"fen","uid","themes","pattern","commentary","review_cue"},"leaked labels")
        answer=json.loads(messages[2]["content"])
        check(len(answer["commentary"]) in (3,4),"length")
        notation={}
        for branch,events in frame["events"].items():
            board=chess.Board(puzzle["fen"])
            for i,event in enumerate(events,1):
                move=board.parse_uci(event["uci"])
                check(board.san(move)==event["san"] and event["id"]==branch+str(i),"notation")
                notation[event["id"]]=event["san"]
                board.push(move)
                check(board.fen()==event["fen"] and board.is_checkmate()==event["mate"],"replay")
                total+=1
        check(" ".join(answer["commentary"]).format(**notation)==log["lesson"],"render")
        check(frame["events"]["A"][0]["uci"]==puzzle["solution_uci"][0],"first move")
        lessons.append((theme,uid,log,puzzle,frame["events"],answer["pattern"]))
    check(themes==Counter({t:25 for t in THEMES}),"counts")
    page="""<!doctype html><html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Chess Coach · 200 lessons</title><style>
body{background:#f4f3ed;color:#123934;max-width:900px;margin:auto;padding:3vw;font:17px/1.6 system-ui}
h1,h2,h3{font-family:Georgia;line-height:1.2}h1{font-size:48px}h2{font-size:34px}h3{font-size:24px;margin:10px 0}
a{color:#125d55}nav a{display:inline-block;margin:4px 12px 4px 0}
article{background:white;border-radius:14px;padding:22px;margin:16px 0;break-inside:avoid}
small{color:#476d64}summary{cursor:pointer}code{overflow-wrap:anywhere}pre{font:22px/1.35 "Segoe UI Symbol",monospace}
</style><header id="top">CHESS COACH &nbsp; / &nbsp; REVIEWED CORPUS</header>
<h1>200 lessons by theme</h1><p>25 per primary puzzle tag · 116 White · 84 Black</p>
<p>The original 32 are marked below. Alternatives are engine comparisons, not observed player mistakes. A theme tag may describe a later point in the game. Board diagrams show White at the bottom.</p><nav>"""
    for t in THEMES:
        page+=f'<a href="#{t}">{t} (25)</a>'
    page+="</nav>"
    for t in THEMES:
        page+=f'<h2 id="{t}">{t}</h2><a href="#top">Back to themes</a>'
        for theme,uid,log,puzzle,ev,title in lessons:
            if t!=theme:
                continue
            label="Original" if uid in initial_ids else "New"
            page+=f'<article id="p{uid}"><small>{uid} · {label} · {log["side"]} to move · Puzzle rating {puzzle["rating"]}</small><h3>{escape(title)}</h3><p>{escape(log["lesson"])}</p>'
            for key,name in [("A","Best"),("C","Alternative")]:
                board=chess.Board(puzzle["fen"])
                san=board.variation_san([chess.Move.from_uci(e["uci"]) for e in ev[key]])
                page+=f'<p><b>{name}</b> &nbsp; {escape(san)}</p>'
            page+='<details><summary>Starting board and FEN</summary><pre>'+chess.Board(puzzle["fen"]).unicode(borders=False)+'</pre><code>'+escape(puzzle["fen"])+'</code></details></article>'
    (folder/"lessons.html").write_text(page+"</html>",encoding="utf8")
    result=dict(replayed_plies=total,verified_rows=len(rows),original_rows=len(old),theme_counts=themes,
                source_sha256=meta["sha256"],page_entries=page.count("<article"))
    save(folder/"verification.json",result)
    print(result)

if __name__=="__main__":
    verify()
