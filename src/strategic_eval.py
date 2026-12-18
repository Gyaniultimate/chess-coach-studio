"""One local text response per frozen strategic prompt, no training."""
import json,time,hashlib
from .preflight import local,OPTS,OUT,save,digest,read
DATA=OUT/'v2/strategic_dev_100'
DEST=OUT/'v2/strategic_v1'
MODEL='chess-coach-qwen35:v1'
HASH='1a5ea3fd485a20243cef28b2c2220deccc6b113673eadd187b475918974d8762'
def prompts():
    path=DATA/'prompts_only.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='5ed5b80f01f99489ba2440e6b8907c535bd5d2c93ea3fbf4a7e4a461537f8fbc'
    rows=read(path)
    assert len(rows)==100 and all([m['role'] for m in r['messages']]==['system','user'] for r in rows)
    return rows

def run():
    rows=prompts()
    (DEST/'raw').mkdir(exist_ok=True,parents=True)
    for i,r in enumerate(rows,1):
        assert r['uid']==f'SV{i:03}'
        path=DEST/'raw'/(r['uid']+'.json')
        meta=dict(uid=r['uid'],mode=r['mode'],model=MODEL,model_digest=HASH,options=OPTS,think=False,prompt=digest(r['messages']))
        if path.exists():
            data=json.loads(path.read_bytes())
            assert all(data[k]==v for k,v in meta.items())
            continue
        assert any(m['name']==MODEL and m['digest']==HASH and not m.get('remote_model') for m in local('tags')['models'])
        start=time.perf_counter()
        res=local('chat',dict(model=MODEL,messages=r['messages'],stream=False,think=False,options=OPTS,keep_alive='5m'))
        save(path,dict(**meta,seconds=time.perf_counter()-start,raw=res['message']['content'],reason=res.get('done_reason'),tokens=res.get('eval_count'),prompt_tokens=res.get('prompt_eval_count')))
        if i%5==0:print(i,flush=True)
if __name__=='__main__':run()

