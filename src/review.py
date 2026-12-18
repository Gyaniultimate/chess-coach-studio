"""Offline review and explicit, human-only export. No training dependencies."""
import argparse
import html
import json
from collections import Counter
from pathlib import Path

from .prepare import collect, digest, write, checks, generate, save, check


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def decisions(root):
    records = {}
    for group in ("dev5","train20","dev5_revision","train20_revision"):
        for d in read(root/group/"drafts.jsonl"):
            uid=d["uid"]
            if group.endswith("_revision"):
                check(records[uid]["status"]=="rewrite","ineligible retry")
                if d["status"]=="rewrite":
                    d["status"]="manual_review"
            records[uid]=d
    for file in sorted((root/"human_edits").glob("*.json")):
        edit=json.loads(file.read_bytes())
        d=records[edit["uid"]]
        check(digest(d)==edit["original"], "source draft changed")
        d.update(answer=edit["answer"], rendered=edit["rendered"], edited=True)
    return records


def eligible(d, rec, row, group, reasons):
    check(d["uid"]==row["puzzle_id"] and group==d["split"]=="train","non-training record")
    check(not reasons and not d["errors"],"unresolved evidence")
    check(d["prompt"]==digest(generate.messages(rec)),"prompt changed")
    check(not checks.verify(rec,d["answer"]),"invalid draft")
    check(d["status"] in ("manual_review","pending_review"),"rejected draft")


def export(root, review):
    choices=json.loads(review.read_bytes())
    check(isinstance(choices,list) and choices,"empty decisions")
    index=decisions(root)
    cases={u:(group,row,rec,reasons) for u,group,row,rec,reasons in collect(root)}
    accepted, audit, seen=[],[],set()
    for decision in choices:
        uid=decision["uid"]
        check(uid not in seen and uid in index and uid in cases,"duplicate or unknown record")
        seen.add(uid)
        d=index[uid]
        check(digest(d)==decision["fingerprint"],"stale review")
        check(decision["decision"] in ("approve","reject"),"missing decision")
        audit.append(decision)
        if decision["decision"]=="reject":
            continue
        group,row,rec,reasons=cases[uid]
        eligible(d,rec,row,group,reasons)
        check(all(decision.get(k) is True for k in ("facts","idea","useful")), "missing audit checks")
        accepted.append(dict(group=row["game_id"],position=" ".join(row["fen"].split()[:4]),
                         messages=generate.messages(rec)+[dict(role="assistant",
                         content=json.dumps(d["answer"],ensure_ascii=False))]))
    dest=root/("review_"+digest(choices)[:16])
    dest.mkdir(exist_ok=True)
    write(dest/"human_review.jsonl",audit)
    write(dest/"approved.jsonl",accepted)
    print(dest,len(accepted))


def report(root):
    stats=json.loads((root/"preparation.json").read_bytes())
    summary=json.loads((root/"summary.json").read_bytes())
    data=decisions(root)
    events={item["uid"]:item for item in read(root/"facts.jsonl")}
    audit=[]
    for uid,d in data.items():
        record=events[uid]
        lines={k:[dict(san=e["san"],fen=e["fen"]) for e in v] for k,v in record["events"].items()}
        audit.append(dict(uid=uid,group=d["split"],status=d["status"],fingerprint=digest(d),
                         start=record["events"]["A"][0]["pre_fen"],lines=lines,
                         lesson=d.get("rendered"," ".join(d["answer"]["commentary"])),
                         judge=d.get("judge",{}).get("verdict",{}).get("reason",str(d["errors"])),
                         allow=d["split"]=="train" and d["status"] in ("pending_review","manual_review")))
    calls=[]
    for folder in ("baseline","baseline_v2","train20","dev5","train20_revision","dev5_revision"):
        for path in (root/folder).glob("*.json"):
            item=json.loads(path.read_bytes())
            calls.append(dict(stage=folder,**{k:item[k] for k in ("model","revision","prompt","input_tokens","output_tokens","seconds")}))
    save(root/"generation_cost_report.json",dict(provider="Ollama loopback", paid_api_usd=0,
         note="Local inference only. Assistant-authored drafts have no separate provider billing data.",
         calls=calls,requests=len(calls),input_tokens=sum(x["input_tokens"] for x in calls),
         output_tokens=sum(x["output_tokens"] for x in calls)))
    counts=Counter(x["status"] for x in audit)
    save(root/"review_summary.json",dict(status=counts,reviewable_train=sum(x["allow"] for x in audit)))
    template=Path(__file__).with_name("review.html").read_text(encoding="utf-8-sig")
    payload=dict(stats=stats,items=audit,issues=read(root/"engine_review.jsonl"),
                 elapsed=round(summary["elapsed"]),status=counts)
    page=template.replace("/*DATA*/",json.dumps(payload).replace("<",r"\u003c"))
    (root/"quality_report.html").write_text(page,encoding="utf8")
    print(counts,"local calls",len(calls),"reviewable train",sum(x["allow"] for x in audit))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--review",type=Path)
    args=p.parse_args()
    if args.review:
        export(args.root,args.review)
    else:
        report(args.root)
