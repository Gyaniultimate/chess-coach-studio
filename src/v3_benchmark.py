"""Local v2 commentary replay, no training."""
from .v3_games import *
import sys,time,statistics
from .preflight import local
from .analysis import OPTIONS
from .iterations import search
from .test_stockfish import engine_path,pack
import chess.engine
def run(arm):
    from . import strategic_live as live
    from unittest.mock import patch
    model='chess-coach-qwen35:v2'
    digest=next(m['digest'] for m in local('tags')['models'] if m['name']==model)
    assert digest=='aa159097945ddf06d62d73c46185edd7f582afa0468da99eb88cafc6289853f9'
    rows=[]
    with chess.engine.SimpleEngine.popen_uci(str(engine_path())) as sf:
        sf.configure(OPTIONS)
        for r in sample()['evaluation']:
            b=chess.Board()
            folder=V/'benchmark'/r['game']
            folder.mkdir(exist_ok=True,parents=True)
            for i,u in enumerate(r['moves'],1):
                path=folder/f'{arm}_{i}.json'
                m=b.parse_uci(u)
                if not path.exists():
                    if arm=="baseline":raise RuntimeError("Baseline requires archived runtime")
                    cache=folder/f'search_{i}.json'
                    if not cache.exists():
                        pk=pack(search(sf,b,25000,1,None)[0],b,b.turn)
                        pl=pk if pk['pv'][0]==u else pack(search(sf,b,25000,1,m)[0],b,b.turn)
                        save(cache,[pk,pl])
                    pk,pl=json.loads(cache.read_bytes())
                    raw=[]
                    def call(route,payload):
                        x=local(route,payload)
                        raw.append(x['message']['content'])
                        return x
                    with patch.object(live,'ollama_local',call):
                        note=live.coach_strategic('commentator',b,model,move=m,best_packed=pk,played_packed=pl,**({} if arm=='baseline' else {'context_level':arm}))
                    assert raw, note
                    save(path,dict(digest=digest,ply=i,game=r['game'],san=b.san(m),fen=b.fen(),raw=raw[0],note=note))
                rows.append(json.loads(path.read_bytes()))
                b.push(m)
            print(arm,len(rows),flush=True)
    print(sum(x['note']['fallback'] for x in rows),statistics.median(x['note']['seconds'] for x in rows))
if __name__=='__main__':run(sys.argv[1])
