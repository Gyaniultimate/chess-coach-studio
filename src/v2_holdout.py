"""Frozen v1 evaluation. No repairs, retries or sampling for training."""
import json
from .splits import OUT,STARTER,external,board_for
from .balanced import student_messages
from .prepare import generate
from .preflight import local,digest
from .eval_ollama import eval_dev21

if __name__=="__main__":
    manifest=json.loads((OUT/'split_42/manifest.json').read_bytes())
    _,hashes,ids=external(STARTER)
    assert hashes==manifest["starter"] and ids==manifest["holdout"]
    model="chess-coach-qwen35:v1"
    expected=json.loads((OUT/'dev_eval/dev21_v1/summary.json').read_bytes())["model_digest"]
    assert any(m["name"]==model and m["digest"]==expected for m in local("tags")["models"])
    folder=OUT/'v2'
    folder.mkdir(exist_ok=True)
    path=folder/'eval_only.jsonl'
    with path.open("w",encoding="utf8") as f:
        for item in json.loads((STARTER/'holdout.json').read_bytes()):
            r=item["audit"]
            messages=student_messages(r)
            row=dict(uid=item["uid"],primary_theme="external",side="white" if board_for(r["source"]).turn else "black",rec=r,messages=messages,schema=generate.shape(r),prompt_sha256=digest(messages))
            print(json.dumps(row),file=f)
    eval_dev21(model,"external50_v1",path)

