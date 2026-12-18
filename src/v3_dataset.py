"""Build draft paired decisions from independent local CC0 games. No model calls."""
from .v3_games import V, TRAIN, sample, exclusions, sha, pos, read
from .pgn_input import parse, annotated
from .strategic_live import prepare_prompt,verify_strategic_output
import chess,chess.pgn,json
from collections import Counter

def write(path,rows):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')

def lesson(b,m,p,ctx):
    f=p['played']
    s=f['san']
    name=f['piece']
    dest=f['destination']
    origin=f['origin']
    a=b.copy()
    a.push(m)
    lead=f"{p['side']} plays {s}."
    if a.is_checkmate():return f"{s} is checkmate.", "Check each possible escape, capture and block to see why none works."
    if a.is_game_over():return f"{s} ends the game in a draw.", "Check the legal moves and draw conditions in the final position."
    if b.is_castling(m):
        return f"{s} puts the king on {dest} and the rook on {'f' if dest[0]=='g' else 'd'}{dest[1]}.", "Before pushing a pawn near the king, check which squares it would stop defending."
    if b.is_en_passant(m):
        return f"{s} takes the pawn on {dest[0]+origin[1]} en passant.", "Trace both vacated squares for newly opened lines."
    if m.promotion:return f"{s} promotes the pawn to a {chess.piece_name(m.promotion)}.", "Check for immediate threats against the new piece."
    if a.is_check():return f"{s} gives check.", "Compare the legal evasions before counting any material gain."
    if b.is_capture(m):
        victim=chess.piece_name(b.piece_type_at(m.to_square))
        verb='recaptures' if ctx.get('link','').startswith('recapture') else 'captures'
        take=next((a.san(x) for x in a.legal_moves if x.to_square==m.to_square),None)
        return f"{s} {verb} the {victim} on {dest}.", (f"Before deciding who benefits, calculate the reply {take} and count what remains." if take and take in f.get('legal_captures_of_mover',[]) else f"Recount the attackers and defenders of {dest} before assuming the exchange is over.")
    if b.is_check():return lead+f" Moving the {name} to {dest} answers the check.", "Once the king is safe, look again for loose pieces."
    if f.get('targets'):
        target=f['targets'][0]
        return f"{s} attacks the {target} from {dest}.", f"Can the {target} escape with a threat of its own? Check that before counting on a gain of time."
    if f.get('guards') and not f.get('central'):
        target=f['guards'][0]
        return f"{s} brings the {name} to {dest}, where it covers the {target}.", f"Before relying on that support, see whether the {name} can legally move if the {target} is taken."
    if f.get('central'):
        sq=' and '.join(f['central'])
        if f.get('guards'):
            target=f['guards'][0]
            return f"From {dest}, the {name} covers {sq} after {s} and guards the {target}.", f"Check whether an exchange on {dest} would leave the {target} exposed."
        if f.get('opened'):
            who,t=f['opened'][0]
            return f"{s} attacks {sq} and opens a line for the {who} toward {t}.", f"Before using that line, check whether the {name} on {dest} needs support."
        return f"{s} puts the {name} on {dest}, where it attacks {sq}.", f"Count both sides' defenders of {sq} before committing another piece to the center."
    if f.get('opened'):
        who,sq=f['opened'][0]
        return f"{s} clears {origin}, giving the {who} a line to {sq}.", f"Check whether the newly accessible square {sq} is defended before using that line."
    if name in ['knight','bishop'] and origin[1]==('1' if b.turn else '8') and dest[1]!=origin[1]:
        return f"{s} brings the {name} off the back rank to {dest}.", "Before moving it again, compare the benefit with bringing another piece into play."
    if name=='pawn':
        return lead+f" The pawn leaves {origin} for {dest}.", f"Which squares did the pawn cover from {origin}? Check whether another piece can take over that job."
    return lead+f" The {name} shifts from {origin} to {dest}.", f"Compare what the {name} protected from {origin} with what it covers from {dest}."

def positions(r):
    b=chess.Board()
    for i,u in enumerate(r['moves']):
        yield i,b.copy(),b.parse_uci(u)
        b.push_uci(u)

def build():
    groups=sample()
    deny=exclusions()
    for r in groups['evaluation']+groups['blind']:
        deny.update('fen:'+pos(b) for _,b,_ in positions(r))
    out=V/'draft'
    out.mkdir(exist_ok=True)
    rows=[]
    stats=Counter()
    for part in ['pilot','extension']:
        ledger=[]
        for r in groups[part]:
            g=chess.pgn.Game()
            g.headers.update(Site='https://lichess.org/'+r['game'],Result=r['result'])
            node=g
            pool=list(positions(r))
            chosen=set()
            for side in [0,1]:
                available=[i for i,b,m in pool if i%2==side and 'fen:'+pos(b) not in deny]
                for target in [5,len(pool)//2,len(pool)-4]:
                    i=min(available,key=lambda j:abs(j-target))
                    chosen.add(i)
                    deny.add('fen:'+pos(pool[i][1]))
                    available=[j for j in available if 'fen:'+pos(pool[j][1]) not in deny]
            for i,b,m in pool:
                node=node.add_main_variation(m)
                if i not in chosen:continue
                for mode in ['commentator','coach']:
                    msgs,p,ctx=prepare_prompt(mode,b,'draft',move=m)
                    short,more=lesson(b,m,p,ctx)
                    answer=short if mode=='commentator' else short+' '+more
                    errors=verify_strategic_output(mode,p,b,answer)
                    if errors:raise ValueError((r['game'],i,answer,errors))
                    msgs.append(dict(role='assistant',content=answer))
                    rows.append(dict(group=r['game'],position=pos(b),messages=msgs))
                node.comment=answer
                stats[part]+=1
                stats['current_match']+=bool(ctx['current'])
            path=out/(r['game']+'.pgn')
            path.write_text(str(g)+'\n',encoding='utf8')
            parsed=parse(path.read_text(encoding='utf8'))
            imported=[x for x in annotated(parsed) if x['comment']]
            assert [m.uci() for m in parsed.mainline_moves()]==r['moves']
            assert len(imported)==6
            for item,row in zip(imported,rows[-11::2]):
                assert item['comment']==row['messages'][-1]['content'] and pos(chess.Board(item['before']))==row['position']
                ledger.append(dict(game=r['game'],source=g.headers['Site'],moves='Lichess CC0 2013-01',prose='original generated draft',sha256=sha(path),**item))
        write(out/(part+'.jsonl'),ledger)
    assert len(rows)==1800 and len(set(x['position'] for x in rows))==900
    original=read(TRAIN)
    seen={x['messages'][-1]['content'] for x in original}
    selected=[]
    for j in range(0,len(rows),2):
        pair=rows[j:j+2]
        targets={r['messages'][-1]['content'] for r in pair}
        if targets & seen:continue
        seen.update(targets)
        selected.extend(pair)
    stats['deduplicated_pairs']=len(selected)//2
    write(out/'candidate.jsonl',original+selected)
    combined=original+rows
    write(out/'mixed.jsonl',combined)
    stats['unique_targets']=len(set(x['messages'][-1]['content'] for x in rows))
    report=dict(counts=dict(stats),status='DRAFT - review required',rows=len(combined),base=sha(TRAIN),candidate=sha(out/'candidate.jsonl'),mixed=sha(out/'mixed.jsonl'),split=sha(V/'games.json'))
    (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
if __name__=='__main__':build()

