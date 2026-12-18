"""Replay frozen outputs through the same checker without regenerating."""
from .v3_games import V,sample,sha
from .strategic_live import prepare_prompt,verify_strategic_output,deterministic_strategic_fallback
from .openings import after_move
import statistics,json,chess,random
def run():
    report={}
    queue=[]
    for arm in ['baseline','lookup','history']:
        times=[]
        flags=displayed=fallback=matches=0
        for r in sample()['evaluation']:
            b=chess.Board()
            folder=V/'benchmark'/r['game']
            for i,u in enumerate(r['moves'],1):
                x=json.loads((folder/f'{arm}_{i}.json').read_bytes())
                pk,pl=json.loads((folder/f'search_{i}.json').read_bytes())
                m=b.parse_uci(u)
                assert x['fen']==b.fen() and x['san']==b.san(m)
                _,p,c=prepare_prompt('commentator',b,'',m,pk,pl)
                n=x['note']
                times.append(n['seconds'])
                flags+=bool(verify_strategic_output('commentator',p,b,x['raw']))
                body=n['text']
                if c['announce'] and body.startswith(c['announce']):body=body[len(c['announce']):].lstrip(' \u2014')
                displayed+=bool(verify_strategic_output('commentator',p,b,body))
                matches+=bool(c['current'])
                fallback+=n['fallback']
                queue.append(dict(arm=arm,game=r['game'],ply=i,before=b.fen(),san=x['san'],raw=x['raw'],shown=n['text']))
                b.push(m)
        assert len(times)==80
        report[arm]=dict(n=len(times),fallback=fallback,median=statistics.median(times),p95=sorted(times)[75],
                         current_matches=matches,raw_flags=flags,shown_flags=displayed,digest=x['digest'])
    random.Random(259).shuffle(queue)
    keys=[q.pop('arm') for q in queue]
    for name,data in [('report',report),('review',queue),('key',keys)]:
        (V/'benchmark'/(name+'.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
    print(report)
if __name__=='__main__':run()
