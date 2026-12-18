"""Offline opening positions and past-only narrative. No model classification."""
from pathlib import Path
import csv,json,hashlib,chess
from functools import lru_cache
REV='48a8c0e733facfdc9a3723fe882e51ec28014074'
BASE=Path(__file__).resolve().parents[1]/'Data/openings'/REV
def build():
    entries={}
    hashes={}
    count=0
    for p in sorted(BASE.glob('*.tsv')):
        hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        for row in csv.DictReader(p.open(encoding='utf-8-sig'),delimiter='\t'):
            b=chess.Board()
            for token in row['pgn'].split():
                if not token.endswith('.'):b.push_san(token)
            entries.setdefault(b.epd(),[]).append([row['eco'],row['name'],' '.join(m.uci() for m in b.move_stack)])
            count+=1
    assert len(hashes)==5 and count>2000
    path=BASE/'positions.json'
    path.write_text(json.dumps(entries,ensure_ascii=False),encoding='utf8')
    report=dict(revision=REV,source='https://github.com/lichess-org/chess-openings',license='CC0',files=hashes,
                lines=count,positions=len(entries),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (BASE/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
@lru_cache(maxsize=1)
def index():
    raw=(BASE/'positions.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=json.loads((BASE/'manifest.json').read_bytes())['sha256']:
        raise ValueError('Opening index changed')
    return json.loads(raw)

def identify(b):
    rows=index().get(b.epd(),[])
    if not rows:return None
    seq=' '.join(m.uci() for m in b.move_stack)
    exact=[row for row in rows if seq and row[2]==seq]
    rows=exact or rows
    names={r[1] for r in rows}
    if len(names)>1:names={n.split(':')[0] for n in names}
    if len(names)!=1:return None
    codes={r[0] for r in rows}
    return dict(name=next(iter(names)),eco=next(iter(codes)) if len(codes)==1 else '',
                match='sequence' if exact else 'position',ply=len(b.move_stack) or None)

def narrative(b):
    current=identify(b)
    last=current
    prev=None
    trail=[]
    copy=b.copy()
    while copy.move_stack and (len(trail)<6 or not last or not prev):
        move=copy.pop()
        if len(trail)<6:
            trail.append(('W' if copy.turn else 'B')+str(copy.fullmove_number)+' '+copy.san(move))
        if not prev:prev=identify(copy)
        last=last or prev
    def display(item):return (item['eco']+' '+item['name']).strip() if item else ''
    return dict(current=current,last_named=last,recent=trail[::-1],
        opening_label=display(current) if current else 'Last named: '+display(last) if last else '',
        announce=display(current) if current and display(prev)!=display(current) else '',
        threefold=b.is_repetition(3) if len(b.move_stack)>=8 else False)

def after_move(b,m):
    a=b.copy()
    a.push(m)
    ctx=narrative(a)
    if len(b.move_stack):
        prev=b.peek()
        if b.is_capture(m) and m.to_square==prev.to_square:
            old=b.copy()
            old.pop()
            if old.is_capture(prev):ctx['link']='recapture on '+chess.square_name(m.to_square)
        if b.is_check():ctx['link']='answers check from '+ctx['recent'][-2]
    return ctx

if __name__=='__main__':build()

