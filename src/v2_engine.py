"""Resumable Stockfish evidence. Two independent budgets, score from mover POV."""
import chess.engine,json,threading
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from .v2_games import ROOT,AREAS
from .test_stockfish import pack,engine_path,save
from .iterations import search
from .analysis import OPTIONS
from .starter_helpers import reliable

tls=threading.local()
engines=[]
def init():
    tls.sf=chess.engine.SimpleEngine.popen_uci(str(engine_path()),timeout=60)
    tls.sf.configure(OPTIONS)
    engines.append(tls.sf)

def work(r):
    try:return analyze(r)
    except ValueError as exc:
        print("reject",r["game"],exc,flush=True)
        return dict(close=False,gap=None)

def analyze(r):
    dest=ROOT/'evidence'/(r['game']+'.json')
    if dest.exists():
        cached=json.loads(dest.read_bytes())
        assert cached["fen"]==r["fen"]
        return cached
    b=chess.Board()
    for u in r['moves'][:r['ply']]:b.push_uci(u)
    assert b.fen()==r['fen']
    move=b.parse_uci(r['moves'][r['ply']])
    def probe(n,m=None):
        lines=search(tls.sf,b,n,1 if m else 2,m)
        return [dict(pack(x,b,b.turn),incomplete=x['iteration']['incomplete']) for x in lines]
    lo=probe(10000)
    hi=probe(30000)
    def clean(a,c):
        return not a['incomplete'] and not c['incomplete'] and reliable(a,c,60)
    stable=clean(lo[0],hi[0]) and lo[0]['pv'][0]==hi[0]['pv'][0]
    close=all(clean(x,y) and 'cp' in y['score'] for x,y in zip(lo,hi)) and all(
        0<=pair[0]['score']['cp']-pair[1]['score']['cp']<=30 for pair in (lo,hi)) and (
        {x['pv'][0] for x in lo}=={x['pv'][0] for x in hi})
    played=[]
    if r['area']!='choices':
        for n,ls in [(10000,lo),(30000,hi)]:
            hit=next((l for l in ls if l['pv'][0]==move.uci()),None)
            played.append(hit or probe(n,move)[0])
    gap=None
    if played and stable and clean(*played) and 'cp' in hi[0]['score'] and 'cp' in played[1]['score']:
        diffs=[x[0]['score']['cp']-y['score']['cp'] for x,y in zip([lo,hi],played)]
        if min(diffs)>=0 and abs(diffs[0]-diffs[1])<=60:gap=diffs[1]
    result=dict(game=r['game'],fen=b.fen(),engine=tls.sf.id,low=lo,high=hi,played=played,stable=stable,close=close,gap=gap)
    save(dest,result)
    return result

def run():
    (ROOT/'evidence').mkdir(exist_ok=True)
    rows=json.loads((ROOT/'games.json').read_bytes())
    counts=Counter()
    rows.sort(key=lambda r:r['area']!='choices')
    try:
        with ThreadPoolExecutor(max_workers=5,initializer=init) as pool:
            for i,(r,e) in enumerate(zip(rows,pool.map(work,rows)),1):
                if e['close'] if r['area']=='choices' else e['gap'] is not None:counts[r['area']]+=1
                if i%250==0:print(i,counts,flush=True)
    finally:
        for engine in engines:engine.quit()
    print(counts)
if __name__=='__main__':run()
