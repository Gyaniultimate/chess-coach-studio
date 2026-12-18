"""Staged local-only teacher. Dry run is the default. Never assigns human approval."""
import argparse
import json
from pathlib import Path
import urllib.request

from .prepare import collect, checks, generate, check, digest, save, write
from .teacher import judge


def screen(record, raw):
    errors = checks.verify(record, raw)
    if errors:
        return "rejected", errors, None
    review = judge(record,json.loads(raw))
    if review["verdict"]["factual_error"] or review["score"]<85:
        return "rejected", [review["verdict"]["reason"]], review
    if review["score"]<95:
        return "rewrite", [review["verdict"]["reason"]], review
    return "pending_review", [], review


def generate_one(folder, uid, rec, model, revision):
    history = []
    for attempt in range(2):
        path=folder/f"{uid}_{attempt}.json"
        if path.exists():
            item=json.loads(path.read_bytes())
        else:
            feedback=history[-1] if history else None
            result=generate.generate(rec,model=model,feedback=feedback)
            state,errors,assessment=screen(rec,result["raw"])
            if state=="rewrite" and attempt:
                state="manual_review"
            item=dict(uid=uid, attempt=attempt, model=model, revision=revision, provider="ollama",
                      prompt=digest([generate.messages(rec),feedback]), judge=assessment,
                      status=state,errors=errors,**result)
            save(path,item)
        history.append(item)
        if item["status"]!="rewrite":
            break
    return history


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--limit",type=int,choices=[5,20],default=5)
    p.add_argument("--model",default=generate.MODEL)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--local",action="store_true")
    args=p.parse_args()
    available={x["uid"] for x in map(json.loads,(args.root/"prompts.jsonl").read_text(encoding="utf8").splitlines())
               if x["split"]=="train"}
    selected=[(uid,rec) for uid,group,_,rec,why in collect(args.root)
              if group=="train" and not why and uid in available][:args.limit]
    requests=[dict(uid=u, messages=generate.messages(r),schema=generate.shape(r)) for u,r in selected]
    if not args.local:
        write(args.root/f"dry_run_{args.limit}.jsonl",requests)
        print(len(requests),"prompts. Max local calls including one rewrite and judging:",4*len(requests))
        return
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            "http://127.0.0.1:11434/api/tags",timeout=10) as f:
        models={m["name"]:m for m in json.load(f)["models"]}
    check(args.model in models and args.model!="llama3.1:latest","need distinct local teacher")
    teacher=models[args.model]
    check(not teacher.get("remote_host") and not teacher.get("remote_model")
          and "cloud" not in args.model and teacher["size"]>100000000,"require local model")
    folder=args.root/("local_"+digest([teacher["digest"],requests])[:16])
    folder.mkdir(exist_ok=True)
    records=[x for uid,rec in selected for x in generate_one(folder,uid,rec,args.model,teacher["digest"])]
    write(folder/"drafts.jsonl",records)
    write(folder/"rejected.jsonl",[x for x in records if x["status"]=="rejected"])


if __name__=="__main__":
    main()
