"""Rebuild the reviewed 32-record snapshot. No model calls or training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import chess
from .prepare import check, collect, digest, write, generate, facts, checks
from .review import read, decisions
from .splits import OUT, local_keys, external, STARTER
from .puzzle_validation import validate

VERSION="board-evidence-1"


def student_messages(rec):
    messages=generate.messages(rec)
    content=json.loads(messages[1]["content"])
    def pieces(fen):
        b=chess.Board(fen)
        return {("white" if c else "black"):sorted(facts.unit(b,s) for s,p in b.piece_map().items()
                if p.color==c) for c in [True,False]}
    events=facts.events(rec)
    a=events["A"]
    content["pieces_by_square"]={"start":pieces(a[0]["pre_fen"]),"after_"+a[-1]["id"]:pieces(a[-1]["fen"])}
    messages[1]["content"]=json.dumps(content,separators=(",",":"))
    return messages


def replay(row,rec):
    ev=facts.events(rec)
    boards={}
    check(not rec["issues"] and rec["contrast"]["reliable"],"unstable")
    check(ev["A"][0]["uci"]==row["solution_uci"][0],"first move")
    for key,events in ev.items():
        b=chess.Board(row["fen"])
        boards[key]=[b.copy()]
        for e in events:
            m=b.parse_san(e["san"])
            check(m.uci()==e["uci"] and b.fen()==e["pre_fen"],"bad event")
            b.push(m)
            check(b.fen()==e["fen"] and b.legal_moves.count()==e["replies"],"bad frame")
            boards[key].append(b.copy())
    return boards


def tactical_check(uid,boards):
    a=boards["A"]
    sq=chess.parse_square
    if uid=="0Fvam":
        check(a[0].piece_at(chess.E7)==chess.Piece(chess.KNIGHT,True),"missing knight")
        for src,dst in [("e1","e8"),("f7","c7")]:
            check(sq(dst) not in a[0].attacks(sq(src)) and sq(dst) in a[1].attacks(sq(src)), "clearance")
    if uid=="00lvP":
        check(a[5].turn==chess.WHITE and a[6].is_check() and a[6].peek().uci()=="a6d3","wrong mover")
    if uid in ("00o5f","0516t","04E5q","04Fmz"):
        i,s={"00o5f":(1,"g7"),"0516t":(1,"b7"),"04E5q":(2,"g7"),"04Fmz":(1,"g7")}[uid]
        check(a[i].is_pinned(chess.BLACK,sq(s)), "pin missing "+uid)
    if uid=="0XicM":
        check(chess.C7 in a[0].attacks(chess.C4) and chess.C7 not in a[2].attacks(chess.C4),"king interference")
    if uid=="0BTl3":
        check(chess.H2 not in a[0].attacks(chess.C7) and chess.H2 in a[1].attacks(chess.C7),"queen path")
    if uid=="08sRt":
        check(chess.D2 in a[5].attacks(chess.E4),"queen defense")
    if uid=="00TOX":
        check(a[1].is_check() and chess.F6 in a[1].attacks(chess.D5),"fork")
    if uid=="00bFH":
        check(chess.B3 in a[0].attacks(chess.B1) and chess.B3 not in a[2].attacks(chess.E1),"deflection")
    if uid=="08kas":
        check(a[-1].king(True)==chess.C4 and a[-1].king(False)==chess.C6 and not a[-1].turn,"opposition")


def build(root):
    out=root/"balanced_v1"
    out.mkdir(exist_ok=True)
    approved=read(root/"delegated_review/decisions.jsonl")
    base=decisions(root)
    chosen={v["uid"]:base[v["uid"]] for v in approved if v["split"]=="train" and v["decision"]=="approve"}
    prior=set(chosen)
    for name in ["balanced_a","balanced_b"]:
        for d in read(root/name/"drafts.jsonl"):
            check(d["uid"] not in chosen and not d["errors"],"duplicate or invalid")
            chosen[d["uid"]]=d
    split=json.loads((OUT/"split_42/manifest.json").read_bytes())
    sets, hashes, _=external(STARTER)
    check(hashes==split["starter"],"starter changed")
    forbidden=set.union(*sets.values())
    for row in validate()[0]:
        if row["puzzle_id"] not in split["train"]:
            forbidden.update(local_keys(row))
    votes={v["uid"]:v for v in json.loads((root/"chat_review.json").read_bytes())}
    records,logs=[],[]
    edits=json.loads((out/"review_notes.json").read_text(encoding="utf-8-sig"))
    for uid,group,row,rec,why in collect(root):
        if uid not in chosen:
            continue
        check(group=="train" and uid in split["train"] and not why, "split or engine issue")
        keys=local_keys(row)
        check(not keys & forbidden,"leakage "+uid)
        forbidden.update(keys)
        boards=replay(row,rec)
        tactical_check(uid,boards)
        d=chosen[uid]
        check(d["prompt"]==digest(generate.messages(rec)),"prompt mismatch")
        answer=json.loads(json.dumps(d["answer"]))
        note=edits[uid]
        if uid in votes:
            check(votes[uid]["fingerprint"]==digest(d) and votes[uid]["decision"]=="approve"
                  and len(note)==1,"user review changed")
        if len(note)>1:
            answer["commentary"][note[1]]=note[2]
        errors=checks.verify(rec,answer)
        check(not errors,uid+str(errors))
        messages=student_messages(rec)
        check(all(x not in messages[1]["content"] for x in [uid,row["fen"],"primary_theme","review_cue","solution_uci","commentary"]), "prompt leak")
        logs.append(dict(uid=uid,primary_theme=row["primary_theme"],side=row["side_to_move"],
                    source="user_chat" if uid in votes else "assistant_delegated",
                    previous=uid in prior,review=note[0],revised=answer!=d["answer"],
                    judge_score=d["judge"]["score"],judge_flag=d["judge"]["verdict"]["factual_error"],
                    prompt=digest(messages),lesson=checks.render(rec,answer),game=row["game_id"]))
        records.append(dict(group=row["game_id"],position=" ".join(row["fen"].split()[:4]),
                       messages=messages+[dict(role="assistant",content=json.dumps(answer,ensure_ascii=False))]))
    counts=Counter(d["primary_theme"] for d in logs)
    check(len(counts)==8 and set(counts.values())=={4} and len(records)==len(chosen)==32,"balance")
    write(out/"training_candidates.jsonl",records)
    write(out/"audit.jsonl",logs)
    check(read(out/"training_candidates.jsonl")==records,"round trip")
    manifest=dict(prompt_version=VERSION, split=digest(split),sha256=digest(records),themes=counts,
                  sides=Counter(x["side"] for x in logs), reviewers=Counter(x["source"] for x in logs),
                  prior=len(prior),added=len(records)-len(prior),training_started=False)
    write(out/"manifest.json",[manifest])
    print(manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    build(p.parse_args().root)
