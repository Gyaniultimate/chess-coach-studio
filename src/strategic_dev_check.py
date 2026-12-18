"""Offline tokenizer-only readback of the validation release."""
import json,statistics
from .strategic_dev import read,sha,DEST,TRAIN
from .train_qwen35 import AutoTokenizer,check_disjoint,encode_row
from .preflight import MODEL

def run():
    meta=json.loads((DEST/'manifest.json').read_bytes())
    assert sha(TRAIN)==meta['train_sha256']
    for name,digest in meta['sha256'].items():assert sha(DEST/name)==digest
    rows=read(DEST/'dev_100.jsonl')
    prompts=read(DEST/'prompts_only.jsonl')
    audit=read(DEST/'review.jsonl')
    assert len(rows)==len(prompts)==len(audit)==100
    check_disjoint(read(TRAIN),rows)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    lengths=[]
    for r,p,a in zip(rows,prompts,audit):
        assert r['messages'][:2]==p['messages'] and len(p['messages'])==2
        assert p['uid']==a['uid'] and p['group']==a['game']==r['group']
        lengths.append(sum(map(len,encode_row(tok,r,1536))))
    result=dict(rows=len(rows),max=max(lengths),median=statistics.median(lengths),cap=1536,train_overlap=0,sha256=meta['sha256']['dev_100.jsonl'])
    (DEST/'readback.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)
if __name__=='__main__':run()
