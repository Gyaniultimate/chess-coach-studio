"""Strategic development set only. No inference, adapter or training."""
import json,hashlib,chess
from collections import Counter
from .v2_games import ROOT,pos
from .v2_lessons import create
from .expand import blocked
from .strategic import label
from .splits import OUT
from .starter_helpers import reliable

DEST=ROOT/'strategic_dev_100'
TRAIN=ROOT/'release_1000/train_1000.jsonl'
MODES=['analyst','hint','teacher','coach','commentator']
def read(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,rows):p.write_bytes(b''.join((json.dumps(x,ensure_ascii=False)+'\n').encode() for x in rows))
def exclusions():
    assert sha(TRAIN)=='fa65a664821d81b41b5943778edc2ee40342483872816bdda676b911a05a9e7e'
    denied=blocked()
    for r in read(TRAIN)+read(OUT/'colab_bundle_v1/dev_eval_21.jsonl'):
        denied.update(['game:'+r['group'],'fen:'+r['position']])
    return denied

def make(r,mode,e):
    b=chess.Board(r['fen'])
    m=b.parse_uci(r['moves'][r['ply']])
    area='choices' if mode=='analyst' else r['area']
    if mode=='hint':
        if not b.is_check() or b.legal_moves.count()<2:return
        counts=Counter('king' if b.piece_type_at(x.from_square)==6 else 'capture' if b.is_capture(x) else 'block' for x in b.legal_moves)
        checkers=[label(b,q) for q in b.checkers()]
        context=dict(mode='hint',area=area,side='White' if b.turn else 'Black',fen=b.fen(),checking=checkers,evasions=counts)
        system="Give a short defensive hint. Identify the checking piece and legal ways to respond without giving the answer move."
        msgs=[dict(role='system',content=system),dict(role='user',content=json.dumps(context,separators=(',',':')))]
        key=','.join(sorted(counts))
    else:
        draft=create(r,e,area)
        if not draft:return
        row,key=draft
        msgs=row['messages'][:2]
        context=json.loads(msgs[1]['content'])
        assert context['mode']==mode
    return dict(group=r['game'],position=pos(b),mode=mode,area=area,side=r['side'],band=r['band'],ply=r['ply'],messages=msgs,key=key)

def choose():
    denied=exclusions()
    games=json.loads((ROOT/'games.json').read_bytes())
    candidates=[]
    for r in games:
        gid=r['game']
        if 'game:'+gid in denied or 'fen:'+pos(chess.Board(r['fen'])) in denied:continue
        path=ROOT/'evidence'/(gid+'.json')
        if not path.exists():continue
        e=json.loads(path.read_bytes())
        if e['fen']!=r['fen']:raise ValueError(gid)
        candidates.append((r,e))
    rows=[]
    for mode in MODES:
        for side in 'wb':
            pool=[]
            for r,e in candidates:
                if 'game:'+r['game'] in denied or r['side']!=side:continue
                if mode=='analyst':
                    if not e['close'] or abs(e['high'][0]['score']['cp'])>150:continue
                elif r['area'] not in dict(hint=['defense'],teacher=['opening','pawns','endgame'],coach=['positional','strategy','defense'],commentator=['commentary'])[mode]:continue
                if mode in ('teacher','coach') and e['gap'] is None:continue
                if mode=='commentator' and r['ply']<4:continue
                d=make(r,mode,e)
                if d:pool.append(d)
            bands=Counter()
            areas=Counter()
            keys=Counter()
            for i in range(10):
                pick=min(pool,key=lambda d:(areas[d['area']],bands[d['band']],keys[d['key']],hashlib.sha256(d['group'].encode()).hexdigest()))
                pool.remove(pick)
                for c,k in [(bands,'band'),(areas,'area'),(keys,'key')]:c[pick[k]]+=1
                denied.update(['game:'+pick['group'],'fen:'+pick['position']])
                rows.append(pick)
    DEST.mkdir(exist_ok=True)
    path=DEST/'selection.jsonl'
    if path.exists():assert rows==read(path)
    else:dump(path,rows)
    print(sha(path),Counter(x['band'] for x in rows))
if __name__=='__main__':choose()
