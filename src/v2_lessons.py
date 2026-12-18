"""Build grounded, auditable lesson drafts. Only final reviewed rows may ship."""
from .v2_games import ROOT,AREAS,pos
from .strategic import features,label,sq
from .preflight import corpus
import json,chess,hashlib
from collections import Counter
from .test_stockfish import save

def compact(f):
    return {k:v for k,v in f.items() if v and k not in ('before','after','opponent','new_contacts','lost_contacts','opened')} | dict(
        opened=f['opened'][:5],home_before=f['before']['home_minors'],home_after=f['after']['home_minors'],
        passed=f['after']['passed'],isolated=f['after']['isolated'],open_files=f['after']['open_files'],
        enemy_passed=f['opponent']['passed'],shield=f['after']['pawn_shield'],king=f['after']['king'])

def effects(f):
    p,d,o=f["piece"],f["destination"],f["origin"]
    a=f['after']
    effects={}
    if f['castle']:
        effects['castle']=f"the king moves to {d} and the rook comes to {'f' if d[0]=='g' else 'd'}{d[1]}"
    if f['capture']:effects['take']="it takes the "+f['capture']
    if f['check']:effects['check']="it gives check"
    if f['in_check']:
        effects['escape']=("the king leaves the line of attack" if p=="king" else "the capture answers the check" if f["capture"] else "the "+p+" blocks the check")
    if f['targets'] and not f['check'] and not f['castle']:
        effects['attack']="the "+p+" attacks the "+f["targets"][0]
    if f['guards'] and not f['castle']:
        effects['guard']="the "+p+" covers the "+f["guards"][0]
    if f['pawn_supported_outpost']:effects['post']="a pawn supports the knight and no opposing pawn on an adjacent file can advance to challenge it"
    if p=='pawn':
        if d in a['passed']:effects['pass']=f"no enemy pawn stands ahead of the {d[0]}-pawn on its file or either adjacent file"
        if d in a['isolated']:effects['iso']=f"there is no friendly pawn on a neighboring file to support the pawn on {d}"
        if d in ('e4','d4','e5','d5'):effects['occupy']=f"the pawn occupies {d} in the center"
    if p=='rook' and d[0] in a['open_files']:effects['file']=f"the rook sits on the open {d[0]}-file"
    if f['central'] and not f['castle']:effects['center']=f"the {p} covers "+' and '.join(f['central'])
    if f['opened']:
        who,where=f['opened'][0]
        effects['line']=f"vacating {o} extends the reach of the {who} to {where}"
    if o in f["before"]["home_minors"] and d[1]!=o[1]:effects['develop']=f"the {p} leaves the back rank"
    if p=='king' and not f['castle'] and d in ('d4','e4','d5','e5'):effects['king']=f"the king steps into the center on {d}"
    if f['gains'] and not f['castle']:effects['gain']=f"from {d} the {p} now covers {f['gains'][0]}"
    if f['legal_captures_of_mover']:effects['risk']="the opponent can take it with "+f['legal_captures_of_mover'][0]
    return effects

PRIORITY=dict(opening='castle develop occupy line center attack',positional='post attack guard center gain line',strategy='castle file line attack guard gain',pawns='pass attack line center guard iso gain',endgame='pass king take attack guard center gain',defense='escape',commentary='take check castle attack develop center line gain',choices='castle take check attack file center line guard develop gain')
def pick(f,area):
    e=effects(f)
    keys=list(dict.fromkeys(PRIORITY[area].split()+list(e)))
    return [(k,e[k]) for k in keys if k in e and k!='risk']

def upper(s):return s[0].upper()+s[1:]
def phrase(f,key,base,seed):
    p,o,d=f['piece'],f['origin'],f['destination']
    options=[base]
    if key=='take':options=[f"the {p} takes the {f['capture']}",f"{f['side']} captures the {f['capture']}"]
    if key=='check':options=[f"{f['side']} gives check"]
    if key=='attack':options.extend([f"the {f['targets'][0]} comes under attack",f"the {p} puts pressure on the {f['targets'][0]}"])
    if key=='guard':options.extend([f"the {f['guards'][0]} has support from the {p}",f"the {p} guards the {f['guards'][0]}"])
    if key=='line':
        who,where=f['opened'][0]
        options.extend([f"the {who} now covers {where} through {o}",f"clearing {o} lets the {who} see {where}"])
    if key=='castle':
        cover=f['after']['pawn_shield']
        if cover:options.append(f"the king reaches {d} with pawn cover on "+', '.join(cover))
    if key=='center':options.append(f"{f['side']} brings the {p} to bear on "+' and '.join(f['central']))
    if key=='develop':options.append(f"{f['side']} brings the {p} off its starting rank")
    if key=='pass':options.append(f"the pawn on {d} is passed, so a piece may have to stop it")
    return options[seed%len(options)]

def guidance(area,f,seed):
    p,d=f['piece'],f['destination']
    if f['check']:return "Look at the legal replies to the check before planning the next move."
    if area=='defense':return ""
    if f['castle']:return "Check which files near the king could open if the pawns advance."
    if area=='strategy' and p=='rook':
        if d[0] in f['after']['open_files']:return "Look for an entry square on that file and check who controls it."
        return ["Which pawn would have to move or be exchanged to open a route for the rook?",
                "Before moving the rook again, check what it would leave undefended.",
                "Can the other rook join it on the same file?",
                "Trace the rook's path up the file to find its first obstacle."][seed%4]
    if area=='pawns':
        if d in f['after']['passed']:return "Count the steps to promotion and compare them with the enemy king's route."
        return ["Check which squares lost pawn protection when the pawn advanced.",
                "Which neighboring pawn could support a further advance?",
                "Look for a pawn exchange that would open a file for a rook.",
                "Can an opposing pawn challenge it, or would a piece have to do the job?"][seed%4]
    if area=='endgame':
        if d in f['after']['passed'] and p=='pawn':return "Count how many moves each king needs to reach the promotion square."
        return ["Compare the two kings' routes to the remaining pawns.",
                "Before agreeing to a trade, picture the pawn ending it could produce.",
                "Which pawn would be hardest for the opposing king to reach?"][seed%3] if f['opponent']['passed'] or f['after']['passed'] else ""
    if area=='opening':return ["Which piece on the back rank still needs a route into play?",
                "Check whether the opponent can challenge the center with tempo.",
                "Before another pawn move, consider whether a minor piece can develop instead."][seed%3]
    if area=='positional' and f['targets']:return "Can the opponent meet the threat while improving a piece?"
    return ""

def create(r,e,area):
    b=chess.Board(r['fen'])
    m=b.parse_uci(r['moves'][r['ply']])
    if area=='choices':m=b.parse_uci(e['high'][0]['pv'][0])
    if m.promotion or b.is_game_over():return
    f=features(b,m)
    if f['mate']:return
    san=f['san']
    ideas=pick(f,area)
    if not ideas:return
    seed=int(hashlib.sha256(r["game"].encode()).hexdigest()[:8],16)
    side=f['side']
    k,idea=ideas[0]
    idea=phrase(f,k,idea,seed)
    context=dict(fen=r['fen'],area=area,side=side)
    mode={'commentary':'commentator','choices':'analyst','strategy':'coach','defense':'coach','endgame':'teacher','opening':'teacher','positional':'coach','pawns':'teacher'}[area]
    if area=='choices':
        alt=b.parse_uci(e['high'][1]['pv'][0])
        if alt.promotion:return
        g=features(b,alt)
        others=pick(g,area)
        if not others:return
        kk,other=others[0]
        other=phrase(g,kk,other,seed+1)
        if idea==other:return
        context.update(options=[compact(f),compact(g)],paired_scores_cp=[{x['san'][0]:x['score']['cp'] for x in pair} for pair in [e['low'],e['high']]],within_30_at_both=True)
        answer=f"{san} and {g['san']} are close in both searches. With {san}, {idea}. With {g['san']}, {other}."
        k+='+'+kk
    else:
        context.update(played=compact(f))
        second=next(((j,x) for j,x in ideas[1:] if x!=idea and j not in ['take','escape'] and not (j=='gain' and k in ['center','attack','guard'])),None)
        if second and second[0]=='center' and all(s in idea for s in f['central']):second=None
        if second:second=(second[0],phrase(f,second[0],second[1],seed+1))
        if area=='commentary':
            answer=f"{side} plays {san}. {upper(idea)}."
            if second:answer+=f" {upper(second[1])}."
        elif area=='defense':
            answer=f"{side} answers the check with {san}." if f["piece"]=="king" else f"With {san}, {idea}."
            if second:answer+=f" {upper(second[1])}."
        else:
            answer=[f"With {san}, {idea}.",f"{side} plays {san}. {upper(idea)}.",f"After {san}, {idea}."][seed%3]
            if second:answer+=f" {upper(second[1])}."
        if second:k+='+'+second[0]
        if f['legal_captures_of_mover'] and area!='commentary':
            answer+=f" Calculate {f['legal_captures_of_mover'][0]} before assuming the {f['piece']} is safe."
            k+='+risk'
        elif area!='commentary' and e['gap'] is not None and e['gap']>=70:
            line=e['high'][0]['san'][:2]
            context['stronger_line']=line
            answer+=f" Compare that with Stockfish's preference, {line[0]}"+(f", when {line[1]} is one possible reply." if len(line)>1 else ".")
            k+='+compare'
        elif area!='commentary' and e['played'][1]['san'][1:2] and not second:
            reply=e['played'][1]['san'][1]
            context['possible_reply']=reply
            answer+=f" How would you respond if {'Black' if b.turn else 'White'} played {reply}?"
            k+='+question'
        if area!='commentary' and '+' not in k.split('+risk')[0].split('+compare')[0].split('+question')[0] and k.endswith('question') and area!='defense' and guidance(area,f,seed):
            answer=answer.split(" How would")[0]+" "+guidance(area,f,seed)
            k=k.replace('question','plan')
        elif area!='commentary' and not k.endswith(('question','risk','compare')) and guidance(area,f,seed):
            answer+=" "+guidance(area,f,seed)
            k+='+plan'
    context['mode']=mode
    sys="You are a chess coach. Use only the supplied evidence. Describe the played move or compare the candidate moves. Distinguish possible replies from actual play. Give concise plain English with SAN, tailored to the requested mode."
    row=dict(group=r['game'],position=pos(b),messages=[dict(role='system',content=sys),dict(role='user',content=json.dumps(context,separators=(',',':'))),dict(role='assistant',content=answer)])
    return row,k

def run():
    rows=json.loads((ROOT/'games.json').read_bytes())
    ev={}
    for r in rows:
        path=ROOT/'evidence'/(r['game']+'.json')
        if path.exists():ev[r['game']]=json.loads(path.read_bytes())
    used=set()
    results=[]
    for area in AREAS:
        for side,n in [('w',48),('b',52)]:
            candidates=[]
            for r in rows:
                gid=r['game']
                if r['side']!=side or gid in used or gid not in ev:continue
                e=ev[gid]
                if area=='choices':
                    if not e['close'] or abs(e['high'][0]['score']['cp'])>220:continue
                elif r['area']!=area:continue
                out=create(r,e,area)
                if not out:continue
                row,key=out
                quality=(4 if e['gap']!=None and e['gap']<=60 else 0)+int('+' in key)*2+int('gain' not in key)+int('risk' not in key)
                candidates.append((r,row,key,quality))
            bands=Counter()
            types=Counter()
            for i in range(n):
                if not candidates:raise ValueError((area,side,i))
                best=max(candidates,key=lambda c:c[3]-0.6*types[c[2]]-2*bands[c[0]['band']])
                candidates.remove(best)
                r,row,key,q=best
                used.add(r['game'])
                bands[r['band']]+=1
                types[key]+=1
                results.append(dict(area=area,side=side,band=r['band'],game=r['game'],ply=r['ply'],rule=key,row=row))
            print(area,side,bands)
    save(ROOT/'drafts.json',results)
if __name__=='__main__':run()
