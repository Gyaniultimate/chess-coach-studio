"""Create the expanded snapshot from reviewed chess evidence, with no training."""
from collections import Counter
import json
import re
import hashlib
import html
import random
import chess

from .expand import ROOT, THEMES, blocked, usable, validate_row, local_keys, OUT
from .balanced import replay, student_messages
from .prepare import check, adapt, facts, checks, digest, write
from .review import read
from .teacher import answer

BASE=OUT/"batch_6eac0652d76e84e2/balanced_v1"
PIECES=dict(zip("PNBRQK",("pawn","knight","bishop","rook","queen","king")))


def contrast(ev, seed):
    c,d=ev["C"][:2]
    name=PIECES[c["piece"]]
    if d["mate"]:
        return "After {C1}, the opponent can give mate immediately with {C2}."
    if d["capture"]:
        target=PIECES[d["capture"]]
        if d["capture_square"]==c["to"]:
            options=["After {C1}, your "+target+" can be taken with {C2}.",
                     "The drawback of {C1} is that {C2} takes your "+target+".",
                     "If you try {C1}, the opposing "+PIECES[d["piece"]]+" can take your "+target+" with {C2}."]
        else:
            options=["Playing {C1} gives the opponent time to take your "+target+" with {C2}.",
                     "After {C1}, watch for {C2} picking up your "+target+"."]
    elif d["checkers"]:
        options=["After {C1}, the check {C2} puts you on the defensive.",
                 "The problem with {C1} is the immediate countercheck {C2}." if c["checkers"] else
                 "The reply {C2} comes with check after {C1}."]
    elif d["piece"]=="K":
        options=["After {C1}, the king can escape with {C2}." if c["checkers"] else
                 "The move {C1} gives the opposing king time for {C2}."]
    else:
        options=["After {C1}, the opposing "+PIECES[d["piece"]]+" can respond with {C2}."]
    return options[seed%len(options)]


def draft(uid,rec,note):
    ev=facts.events(rec)
    title,*sentences=note.split("|")
    if not any("C1" in s for s in sentences):
        sentences.insert(0,contrast(ev,sum(map(ord,uid))))
    text="|".join([title]+sentences)
    text=re.sub(r"(?<![\w{])([AC]\d+)\b",r"{\1}",text)
    return answer(rec,text)


def stream():
    for t,rows in json.loads((ROOT/"pool.json").read_bytes()).items():
        for row in rows:
            uid=row["puzzle_id"]
            path=ROOT/"searches"/(uid+".json")
            if path.exists():
                search=json.loads(path.read_bytes())
                if usable(row,search):
                    yield uid,t,row,adapt(row,search),search


def notes():
    data={}
    for path in sorted(ROOT.glob("review_*.txt")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                uid,note=line.split(" ",1)
                check(uid not in data,"duplicate "+uid)
                data[uid]=note
    return data


def review():
    data=notes()
    counts=Counter()
    for uid,t,row,rec,result in stream():
        if uid not in data:
            continue
        note=data.pop(uid)
        if note.startswith("SKIP"):
            continue
        ans=draft(uid,rec,note)
        errors=checks.verify(rec,ans)
        if errors:
            print(uid,errors)
        else:
            counts[t]+=1
    print(counts,"missing",list(data))


def build():
    from .splits import keys
    from .prepare import collect
    from .test_stockfish import save
    target=ROOT/"release_v1"
    target.mkdir(exist_ok=True)
    rows=read(BASE/"training_candidates.jsonl")
    logs=read(BASE/"audit.jsonl")
    check(len(rows)==len(logs)==32,"base count")
    block=blocked()
    used=set()
    data=notes()
    frames=[]
    old={uid:(row,rec) for uid,group,row,rec,why in collect(BASE.parent)
         if group=="train" and not why}
    for line,log in zip(rows,logs):
        row,rec=old[log["uid"]]
        check(line["messages"][:2]==student_messages(rec),"base prompt")
        check(checks.render(rec,json.loads(line["messages"][2]["content"]))==log["lesson"],"base lesson")
        frames.append(dict(uid=log["uid"],events=facts.events(rec)))
        used.add(log["uid"])
    stats=Counter()
    rejected=[]
    engine_calls=0
    for t,group in json.loads((ROOT/"pool.json").read_bytes()).items():
        for row in group:
            uid=row["puzzle_id"]
            file=ROOT/"searches"/(uid+".json")
            if not file.exists():
                continue
            result=json.loads(file.read_bytes())
            stats[t]+=1
            engine_calls+=sum(5 if "C" in rnd else 3 for rnd in result["rounds"])
            if uid not in data:
                rejected.append(dict(uid=uid,theme=t,reason=result["issues"] or
                    (["reserve"] if usable(row,result) else ["failed score or solution check"])))
                continue
            check(usable(row,result) and result["uid"]==uid and result["fen"]==row["fen"],"engine discrepancy")
            validate_row(row)
            rec=adapt(row,result)
            boards=replay(row,rec)
            ev=facts.events(rec)
            ids=local_keys(row)|keys(boards["A"][0],row["game_id"],uid,
                    [[event["uci"] for event in line] for line in ev.values()])
            check(not ids & block, "overlap "+uid+" "+str(ids & block))
            block.update(ids)
            note=data.pop(uid)
            ans=draft(uid,rec,note)
            lesson=checks.render(rec,ans)
            messages=student_messages(rec)
            check(uid not in used and uid not in messages[1]["content"],"id leak")
            used.add(uid)
            logs.append(dict(uid=uid,primary_theme=t,side=row["side_to_move"],rating=row["rating"],
                      source="assistant_delegated",previous=False,review=ans["pattern"],
                      prompt=digest(messages),lesson=lesson,game=row["game_id"],engine_file="searches/"+file.name))
            rows.append(dict(group=row["game_id"],position=" ".join(row["fen"].split()[:4]),
                       messages=messages+[dict(role="assistant",content=json.dumps(ans,ensure_ascii=False))]))
            frames.append(dict(uid=uid,events=ev))
    check(not data,"missing reviews")
    check(len(used)==len(rows)==len(set(x["position"] for x in rows))==len(set(x["group"] for x in rows))==200,"unique")
    counts=Counter(l["primary_theme"] for l in logs)
    check(counts==Counter({t:25 for t in THEMES}),"theme balance")
    order=list(range(200))
    random.Random(20261218).shuffle(order)
    for name,items in [("training_candidates",rows),("audit",logs),("facts",frames)]:
        path=target/(name+".jsonl")
        final=[items[i] for i in order]
        write(path,final)
        check(digest(read(path))==digest(final),"read back "+name)
    write(target/"excluded.jsonl",rejected)
    stats=dict(total=len(rows),themes=counts,old=32,new=168,analysed=stats,probes=engine_calls,
               sides=Counter(l["side"] for l in logs),reviewers=Counter(l["source"] for l in logs),
               reserves=sum(r["reason"]==["reserve"] for r in rejected),
               plies=sum(len(line) for f in frames for line in f["events"].values()),
               prompt="board-evidence-1",training_started=False,paid_api_usd=0,
               sha256=hashlib.sha256((target/"training_candidates.jsonl").read_bytes()).hexdigest())
    save(target/"manifest.json",stats)
    print(stats)
    return target,logs,frames


if __name__=="__main__":
    build()

