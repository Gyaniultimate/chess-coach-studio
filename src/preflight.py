"""Offline corpus checks and loopback-only baseline. No training."""
import argparse
import hashlib
import json
import statistics
import time
import urllib.request
from collections import Counter
from pathlib import Path
from .review import read
from .test_stockfish import save
from .splits import OUT
from .prepare import digest, checks, generate, check

ROOT=OUT/"preflight_200"
DATA=OUT/"expansion_200/release_v1"
MODEL=Path("models/Qwen3.5-9B")
REV="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
OPTS=dict(temperature=0,seed=29,num_ctx=4096,num_predict=420)


def corpus():
    path=DATA/"training_candidates.jsonl"
    check(hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((DATA/"manifest.json").read_bytes())["sha256"],"corpus changed")
    rows=read(path)
    logs=read(DATA/"audit.jsonl")
    check(len(rows)==len(logs)==200,"incomplete corpus")
    for row,log in zip(rows,logs):
        check(row["group"]==log["game"] and digest(row["messages"][:2])==log["prompt"],"prompt mismatch")
        yield log["uid"],row,log


def local(route,payload=None):
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req=urllib.request.Request("http://127.0.0.1:11434/api/"+route,
        json.dumps(payload).encode() if payload else None,headers={"Content-Type":"application/json"})
    with client.open(req,timeout=180) as f:
        return json.load(f)


def ask(messages,schema):
    check([m["role"] for m in messages]==["system","user"],"unexpected role")
    t=time.perf_counter()
    result=local("chat",dict(model=generate.MODEL,messages=messages,format=schema,
                           stream=False,options=OPTS,think=False,keep_alive="60s"))
    return dict(raw=result["message"]["content"],seconds=time.perf_counter()-t,
                prompt_tokens=result.get("prompt_eval_count"),generated=result.get("eval_count"),
                reason=result.get("done_reason"),prompt=digest(messages))


def baseline():
    from .lessons200 import stream,BASE
    from .prepare import collect
    from .balanced import student_messages
    dest=ROOT/"ollama"
    dest.mkdir(exist_ok=True,parents=True)
    model=next(m for m in local("tags")["models"] if m["name"]==generate.MODEL)
    check(model["digest"].startswith("56671c2ab938") and not model.get("remote_model"),"unexpected model")
    info=dict(model=model,options=OPTS,thinking=False,attempts=1,prompt_version="board-evidence-1")
    manifest=ROOT/"ollama_manifest.json"
    if manifest.exists():
        check(json.loads(manifest.read_bytes())==info,"baseline settings changed")
    else:
        save(manifest,info)
    records={u:r for u,_,_,r,_ in stream()}
    records.update({u:r for u,_,_,r,_ in collect(BASE.parent)})
    results=[]
    for uid,row,log in corpus():
        r=records[uid]
        msg=row["messages"][:2]
        check(student_messages(r)==msg,"different input")
        path=dest/(uid+".json")
        if not path.exists():
            result=ask(msg,generate.shape(r))
            result.update(uid=uid,theme=log["primary_theme"],errors=checks.verify(r,result["raw"]))
            save(path,result)
        item=json.loads(path.read_bytes())
        check(item["prompt"]==digest(msg),"cached prompt mismatch")
        results.append(item)
        if len(results)%10==0 or len(results)==1:
            print(len(results),sum(not i["errors"] for i in results),round(item["seconds"],2),flush=True)
    times=[x["seconds"] for x in results]
    summary=dict(count=len(results),screened=sum(not i["errors"] for i in results),
        schema_pass=sum(not any(e.startswith(("invalid JSON","wrong JSON")) for e in i["errors"]) for i in results),
        stop_reasons=Counter(i["reason"] for i in results),median=statistics.median(times),
        seconds=sum(times),max_seconds=max(times),p95=sorted(times)[189],
        prompt_tokens=sum(i["prompt_tokens"] for i in results),generated=sum(i["generated"] for i in results),
        top_errors=Counter(e for i in results for e in i["errors"]).most_common(10),
        passes_by_theme=Counter(i["theme"] for i in results if not i["errors"]))
    save(ROOT/"baseline_summary.json",summary)
    print(summary)


if __name__=="__main__":
    baseline()
