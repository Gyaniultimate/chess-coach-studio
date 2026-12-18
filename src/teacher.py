"""Local drafting, independent rubric and review. Never accepts a record automatically."""
import argparse
import json
import time
import urllib.request
from pathlib import Path
from .prepare import collect, digest, write, checks, facts, generate, save, check

RUBRIC = {"facts":30, "idea":25, "sequence":20, "contrast":15, "clarity":10}



def answer(rec, text):
    ev = facts.events(rec)
    pattern, *commentary = text.split("|")
    return dict(pattern=pattern, commentary=commentary,
                forcing_mechanism=[e["id"] for e in ev["A"]],
                blunder_contrast=[e["id"] for e in ev.get("C",[])])


def judge(rec, draft):
    model = "llama3.1:latest"
    history = [{"role":"system","content":"""Independently grade this chess lesson against the supplied events.
Score facts (30), critical idea (25), move order and sequence (20), contrast (15), teaching clarity (10).
Reject invented claims, wrong captures, unjustified forced moves and missing payoffs.
The event placeholders stand for legal moves. Give one concise reason and flag any factual error."""},
               {"role":"user","content":json.dumps([generate.teaching_input(rec),draft])}]
    props = {k:dict(type="integer",minimum=0,maximum=v) for k,v in RUBRIC.items()}
    props.update(factual_error=dict(type="boolean"),reason=dict(type="string"))
    schema = dict(type="object", properties=props, required=list(props), additionalProperties=False)
    payload = dict(model=model, messages=history, stream=False, format=schema,
                   options=dict(temperature=0,num_ctx=4096,num_predict=220,seed=29))
    start = time.perf_counter()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = "http://127.0.0.1:11434/api/"
    with client.open(url+"tags",timeout=10) as f:
        revision = next(m["digest"] for m in json.load(f)["models"] if m["name"]==model)
    with client.open(urllib.request.Request(url+"chat",json.dumps(payload).encode(),
                     headers={"Content-Type":"application/json"}),timeout=180) as f:
        result = json.load(f)
    raw = result["message"]["content"]
    verdict = json.loads(raw)
    checks.Draft202012Validator(schema).validate(verdict)
    return dict(model=model,revision=revision,prompt=digest(history),raw=raw,verdict=verdict,
                score=sum(verdict[k] for k in RUBRIC), seconds=time.perf_counter()-start,
                input_tokens=result["prompt_eval_count"],output_tokens=result["eval_count"])


def run(root, source, split, evaluate=False):
    texts = dict(line.split("|",1) for line in source.read_text(encoding="utf-8-sig").splitlines() if line)
    folder = root/source.stem
    folder.mkdir(exist_ok=True)
    drafts=[]
    for uid, group, row, rec, reasons in collect(root, partial=True):
        if uid not in texts:
            continue
        check(split==group and not reasons, "invalid draft selection "+uid)
        draft = answer(rec,texts[uid])
        errors = checks.verify(rec,draft)
        item = dict(uid=uid, split=split, source="assistant", prompt=digest(generate.messages(rec)),
                    answer=draft, errors=errors, status="rejected" if errors else "pending_review")
        if not errors:
            item["rendered"]=checks.render(rec,draft)
            if evaluate:
                path=folder/(uid+"_"+digest(item)[:12]+".json")
                if not path.exists():
                    save(path,judge(rec,draft))
                assessment=json.loads(path.read_bytes())
                item["judge"]=assessment
                if assessment["verdict"]["factual_error"] or assessment["score"]<85:
                    item["status"]="rejected"
                elif assessment["score"]<95:
                    item["status"]="rewrite"
        drafts.append(item)
        print(uid, errors, item.get("judge",{}).get("score"),item["status"],flush=True)
    check(len(drafts)==len(texts),"missing cases")
    if evaluate:
        write(folder/"drafts.jsonl",drafts)
        write(folder/"rejected.jsonl",[r for r in drafts if r["status"]=="rejected"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("--split",choices=["train","dev"],required=True)
    p.add_argument("--judge",action="store_true")
    args=p.parse_args()
    run(args.root,args.source,args.split,args.judge)
