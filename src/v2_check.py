"""Offline readback of frozen training data. No model load or optimizer."""
from .train_qwen35 import AutoTokenizer,encode_row,check_disjoint,read_jsonl,sha256_file
from .v2_games import ROOT
from .splits import OUT,STARTER,external
from .test_stockfish import save
from .preflight import MODEL
import json,statistics,hashlib
def run():
    folder=ROOT/'release_1000'
    path=folder/'train_1000.jsonl'
    rows=read_jsonl(path)
    meta=json.loads((folder/'manifest.json').read_bytes())
    digest=sha256_file(path)
    assert len(rows)==1000 and digest==meta['sha256']
    check_disjoint(rows,read_jsonl(OUT/'colab_bundle_v1/dev_eval_21.jsonl'))
    sets,hashes,_=external(STARTER)
    assert hashes==json.loads((OUT/'split_42/manifest.json').read_bytes())['starter']
    assert not any('game:'+r['group'] in sets['holdout'] or 'fen:'+r['position'] in sets['holdout'] for r in rows)
    assert rows[:200]==read_jsonl(OUT/'colab_bundle_v1/train_200.jsonl')
    audit=read_jsonl(folder/'reviews_new800.jsonl')
    assert len(audit)==800
    for i,r in enumerate(audit,200):
        assert r['index']==i and rows[i]['group']==r['game'] and r['decision']=='approved'
        assert hashlib.sha256(rows[i]['messages'][2]['content'].encode()).hexdigest()==r['target_sha256']
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    lengths=[list(map(len,encode_row(tok,r,1536))) for r in rows]
    totals=sorted(map(sum,lengths))
    result=dict(sha256=digest,count=len(rows),cap=1536,median=statistics.median(totals),p95=totals[949],max=totals[-1],total=sum(totals),target_tokens=sum(x[1] for x in lengths),dev_overlap=0,holdout_overlap=0)
    save(folder/'readback.json',result)
    print(result)
if __name__=='__main__':run()
