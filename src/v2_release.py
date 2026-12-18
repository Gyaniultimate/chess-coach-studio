"""Review decisions tied to the inspected 800-row selection, never to holdout data."""
import json,hashlib,chess
from collections import Counter
from .v2_games import ROOT,AREAS,pos
from .v2_lessons import create
from .strategic import features,label,sq
from .preflight import DATA,corpus
from .expand import blocked
from .test_stockfish import save
from .starter_helpers import reliable

EDITS={
13:"With f3, White supports the pawn on e4 but takes away the g1 knight's natural developing square. The pawn on g3 still occupies the h4–e1 diagonal.",
50:"Black's f6 covers e5 but leaves the king on e8 exposed along the h5–e8 diagonal. Check whether White can use that diagonal before Black castles.",
65:"Nce7 puts pressure on the pawn on d5. Before taking it, check how White could recapture.",
70:"The f5 push challenges the e4 pawn. Calculate exf5 to see how the pawn structure would change.",
221:"Rf4 attacks the pawn on f6 while keeping the pawn on f2 defended. Check whether Black can interrupt the rook's line along the f-file.",
392:"Black reinforces the pawn on e5 with f6. Which squares did the f-pawn stop protecting?",
617:"White opens with e4, claiming space in the center and controlling d5 and f5. The move also frees the f1 bishop and the queen.",
645:"White plays f3, covering e4. The pawn also occupies the square the g1 knight could have used to develop.",
707:"Both captures on d2 remove the bishop. Qxd2 brings the queen to d2 while Nxd2 leaves her in place. Compare the activity of the two pieces after the exchange.",
744:"Both a3 and c3 attack the knight on b4. The c-pawn would also cover d4, while the a-pawn would leave the c-pawn free to advance later.",
756:"Both moves put pressure on the pawn on c3. With d4 Black uses a pawn, while Bf6 brings the bishop onto the long diagonal toward a1.",
765:"Both Bxf6 and Nxf6 take the knight on f6. Compare which defender you want on f6 and what each move leaves behind.",
790:"Both Nf6 and f5 attack the e4 pawn. Nf6 develops a piece, while f5 commits the f-pawn and leaves f7 vacant."
}
EXPECTED='0e347dd232a4af09aad6edcd18063a59731cb7fd6374f2deec3d38e12ca3262d'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path,rows):
    path.write_bytes(b''.join((json.dumps(r,ensure_ascii=False)+'\n').encode() for r in rows))
def review(i,item,b,m,e):
    row=item['row']
    msg=row['messages']
    context=json.loads(msg[1]['content'])
    text=msg[2]['content']
    reason="Reviewed move and feature combination"
    if i in EDITS:
        text=EDITS[i]
        reason="Edited explanation for this position"
    if item['area']=='defense' and e['gap']==0 and i%3!=0:
        # Legal response classes derived from ALL evasions. Do not show the solution.
        groups=Counter("king" if b.piece_type_at(x.from_square)==6 else "capture" if b.is_capture(x) else "block" for x in b.legal_moves)
        checkers=[label(b,q) for q in b.checkers()]
        context=dict(mode="hint",area="defense",side=context["side"],fen=b.fen(),checking=checkers,evasions=groups)
        threat=" and the ".join(checkers)
        help=[]
        if groups["capture"]:help.append("taking the checking piece")
        if groups["block"]:help.append("blocking the line")
        if groups["king"]:help.append("moving the king")
        text=f"Start with the check from the {threat}. "
        if len(help)>1:text+="Compare "+", ".join(help[:-1])+" and "+help[-1]+"."
        elif groups["king"]:text+="Compare the king's escape squares. Which one keeps it near its defenders?"
        elif groups["capture"]:text+="Which piece should take the checker? Look for a recapture before deciding."
        else:text+="Look for a block. Which piece can interpose without exposing another target?"
        reason="Hint based on legal evasion types"
        msg[0]['content']="Give a short defensive hint. Identify the checking piece and legal ways to respond without giving the answer move."
    if "Before another pawn move" in text:text=text.replace("Before another pawn move","Before pushing a pawn")
    if "Which piece on the back rank still needs a route into play?" in text:text=text.replace("Which piece on the back rank still needs a route into play?","Check whether any pieces on the back rank still need a route into play.")
    if "pawn stands ahead" in text:text=text.replace("no enemy pawn stands ahead of the "+sq(m.to_square)[0]+"-pawn on its file or either adjacent file","the pawn on "+sq(m.to_square)+" has no opposing pawns ahead on its own or neighboring files")
    msg[1]['content']=json.dumps(context,separators=(',',':'))
    msg[2]['content']=text
    return reason,context['mode']

def run():
    draft=ROOT/'drafts.json'
    assert sha(draft)==EXPECTED
    items=json.loads(draft.read_bytes())
    games={r['game']:r for r in json.loads((ROOT/'games.json').read_bytes())}
    old=[r for _,r,_ in corpus()]
    forbidden=blocked()
    out=ROOT/'release_1000'
    out.mkdir(exist_ok=True)
    audit=[]
    rows=[]
    facts=[]
    tally=Counter()
    for i,item in enumerate(items):
        r=games[item['game']]
        row=item['row']
        assert row['group']==r['game'] and 'game:'+r['game'] not in forbidden
        e=json.loads((ROOT/'evidence'/(r['game']+'.json')).read_bytes())
        assert e['fen']==r['fen'] and e['game']==r['game']
        b=chess.Board()
        for u in r['moves'][:r['ply']]:b.push_uci(u)
        assert b.fen()==r['fen'] and pos(b)==row['position'] and 'fen:'+pos(b) not in forbidden
        m=b.parse_uci(r['moves'][r['ply']])
        assert create(r,e,item['area'])==(row,item['rule'])
        for line in e['low']+e['high']+e['played']:
            sim=b.copy()
            for j,u in enumerate(line['pv']):
                mv=sim.parse_uci(u)
                if j<6:assert sim.san(mv)==line['san'][j]
                sim.push(mv)
        if item['area']=='choices':
            assert e['close']
            for pair in (e['low'],e['high']):
                assert 0<=pair[0]['score']['cp']-pair[1]['score']['cp']<=30
                assert all(not x['bound'] and not x['incomplete'] for x in pair)
            assert {x['pv'][0] for x in e['low']}=={x['pv'][0] for x in e['high']}
            moves=[b.parse_uci(x['pv'][0]) for x in e['high']]
        else:
            assert all(x['pv'][0]==m.uci() for x in e['played'])
            moves=[m]
        reason,mode=review(i,item,b,m,e)
        proof=[features(b,x) for x in moves]
        for x,f in zip(moves,proof):
            a=b.copy()
            a.push(x)
            assert f['check']==a.is_check() and f['san']==b.san(x)
            for reply in f['legal_captures_of_mover']:assert a.is_capture(a.parse_san(reply))
            for who,end in f['opened']:
                origin=chess.parse_square(who[-2:])
                target=chess.parse_square(end)
                assert target in a.attacks(origin) and target not in b.attacks(origin)
        for u in r['moves'][r['ply']:]:b.push_uci(u)
        context=json.loads(row['messages'][1]['content'])
        text=row['messages'][2]['content']
        assert text and row['position'].split()[1]==item['side']
        if mode=='hint':assert sum(context['evasions'].values())==chess.Board(r['fen']).legal_moves.count()
        else:assert all(f['san'] in text for f in proof),(i,text)
        facts.append(dict(game=r['game'],features=proof))
        tally[item['area'],item['side']]+=1
        audit.append(dict(index=200+i,game=r['game'],ply=r['ply'],area=item['area'],band=r['band'],mode=mode,
            decision='approved',reviewer='assistant',scope=reason,rule=item['rule'],target_sha256=hashlib.sha256(text.encode()).hexdigest()))
        rows.append(row)
    assert tally==Counter({(a,s):n for a in AREAS for s,n in [('w',48),('b',52)]})
    allrows=old+rows
    assert len(allrows)==len({r['group'] for r in allrows})==len({r['position'] for r in allrows})==1000
    assert Counter(r['position'].split()[1] for r in allrows)==dict(w=500,b=500)
    path=out/'train_1000.jsonl'
    path.write_bytes((DATA/'training_candidates.jsonl').read_bytes().rstrip(b'\r\n')+b'\n'+b''.join((json.dumps(r,ensure_ascii=False)+'\n').encode() for r in rows))
    assert [json.loads(line) for line in path.read_bytes().splitlines()]==allrows
    dump(out/'reviews_new800.jsonl',audit)
    dump(out/'features_new800.jsonl',facts)
    meta=dict(sha256=sha(path),count=1000,old_sha256=sha(DATA/'training_candidates.jsonl'),old_audit='outputs/expansion_200/release_v1/audit.jsonl',draft_sha256=EXPECTED,areas=Counter(x['area'] for x in audit),modes=Counter(x['mode'] for x in audit),bands=Counter(x['band'] for x in audit),sides=dict(white=500,black=500),training_started=False)
    save(out/'manifest.json',meta)
    print(meta)
if __name__=='__main__':run()
