"""Validate and export the reviewed strategic validation set only."""
import csv,re
from .strategic_dev import (DEST,TRAIN,ROOT,MODES,read,dump,sha,exclusions,make,
                            json,chess,Counter,pos,reliable)
SEL='2fd4813be2a1cd082573dc66abbc77709185ab06932b5422376cbd6a5df3bb5b'
ANS='b682e9eb8f64eb3e8a50d53690ff7a15e95b5a0f8b75125c378b91607014e400'
def verify(d,r,e,text):
    mode=d['mode']
    b=chess.Board()
    for u in r['moves'][:r['ply']]:b.push_uci(u)
    assert pos(b)==d['position'] and b.fen()==e['fen']==r['fen']
    assert e['game']==r['game']==d['group'] and d['side']==('w' if b.turn else 'b')
    assert make(r,mode,e)==d
    c=json.loads(d['messages'][1]['content'])
    assert c['mode']==mode and c['fen']==b.fen()
    for line in e['low']+e['high']+e['played']:
        a=b.copy()
        for j,u in enumerate(line['pv']):
            m=a.parse_uci(u)
            if j<6:assert a.san(m)==line['san'][j]
            a.push(m)
    if mode=='analyst':
        for pair in [e['low'],e['high']]:
            assert len(pair)==2 and not any(x['bound'] or x['incomplete'] for x in pair)
            assert 0<=pair[0]['score']['cp']-pair[1]['score']['cp']<=30
            assert {x['san'][0] for x in pair}=={o['san'] for o in c['options']}
        for o in c['options']:
            assert o['san'] in text
            b.parse_san(o['san'])
    elif mode=='hint':
        assert b.is_check() and sum(c['evasions'].values())==b.legal_moves.count()>=2
        assert all(x in text for x in c['checking'])
        assert not any(re.search(r'(?<!\w)'+re.escape(b.san(m))+r'(?!\w)',text) for m in b.legal_moves)
    else:
        m=b.parse_uci(r['moves'][r['ply']])
        assert b.san(m)==c['played']['san'] and b.san(m) in text
        if 'stronger_line' in c:
            assert e['stable'] and e['gap']>=70 and reliable(*e['played'],60)
            a=b.copy()
            for san in c['stronger_line']:a.push_san(san)
        a=b.copy()
        a.push(m)
        if 'en passant' in text:assert a.is_en_passant(a.parse_san('exf6'))
        if 'connects the rooks' in text:
            s,t=a.pieces(chess.ROOK,b.turn)
            assert t in a.attacks(s)
        for san in c['played'].get('legal_captures_of_mover',[]):assert a.is_capture(a.parse_san(san))
    for u in r['moves'][r['ply']:]:b.push_uci(u)

def run():
    assert sha(DEST/'selection.jsonl')==SEL and sha(DEST/'references.txt')==ANS
    selection=read(DEST/'selection.jsonl')
    answers=(DEST/'references.txt').read_text(encoding='utf-8-sig').splitlines()
    assert len(selection)==len(answers)==len(set(answers))==100
    forbidden=exclusions()
    train=read(TRAIN)
    assert not set(answers)&{r['messages'][2]['content'] for r in train}
    games={r['game']:r for r in json.loads((ROOT/'games.json').read_bytes())}
    prompts,dev,audit=[],[],[]
    for n,(d,text) in enumerate(zip(selection,answers),1):
        uid=f"SV{n:03}"
        group=d['group']
        keys={'game:'+group,'fen:'+d['position']}
        assert not keys&forbidden
        forbidden.update(keys)
        r=games[group]
        e=json.loads((ROOT/'evidence'/(group+'.json')).read_bytes())
        try:verify(d,r,e,text)
        except Exception as err:raise ValueError(uid) from err
        prompt=dict(uid=uid,group=group,position=d['position'],mode=d['mode'],messages=d['messages'])
        prompts.append(prompt)
        dev.append(dict(group=group,position=d['position'],messages=d['messages']+[dict(role='assistant',content=text)]))
        audit.append(dict(uid=uid,game=group,mode=d['mode'],area=d['area'],side=d['side'],ply=d['ply'],
            mover_rating=r['elo'],band=d['band'],decision='approved',reviewer='assistant',
            review='Individual board evidence review and authored reference',evidence='evidence/'+group+'.json'))
    counts=Counter((x['mode'],x['side']) for x in selection)
    assert counts==Counter({(m,s):10 for m in MODES for s in 'wb'})
    for name,data in [('dev_100.jsonl',dev),('prompts_only.jsonl',prompts),('review.jsonl',audit)]:
        dump(DEST/name,data)
        assert read(DEST/name)==data
    with (DEST/'score_template.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['uid','mode','factual_0_2','mode_0_2','clarity_0_1','critical_error','notes'])
        for d in prompts:writer.writerow([d['uid'],d['mode'],'','','','',''])
    meta=dict(purpose='validation only',count=100,train_sha256=sha(TRAIN),selection=SEL,references=ANS,
              modes=Counter(x['mode'] for x in selection),bands=Counter(x['band'] for x in selection),
              topics=Counter(x['area'] for x in selection),per_mode=dict(white=10,black=10),
              sha256={name:sha(DEST/name) for name in ['dev_100.jsonl','prompts_only.jsonl','review.jsonl']})
    (DEST/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(meta)
if __name__=='__main__':run()
