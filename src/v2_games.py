"""One decision per complete game. Public Lichess CC0 standard archive."""
import chess, chess.pgn, zstandard, io, random, json, hashlib
from collections import Counter
from .expand import blocked
from .splits import OUT
from .preflight import corpus
from .test_stockfish import save
from pathlib import Path

ROOT=OUT/'v2'
PGN=Path('Data/raw/lichess_db_standard_rated_2013-01.pgn.zst')
AREAS="opening positional strategy pawns endgame defense commentary choices".split()
def pos(b):
    return ' '.join(b.fen().split()[:4])

def category(b,m):
    piece=b.piece_type_at(m.from_square)
    n=b.ply()
    if b.is_check():
        if b.legal_moves.count()>=2:return ['defense']
        return []
    if len(b.piece_map())<=10:
        return ['endgame'] if piece in [1,6,4] else []
    if n<14:
        return ['opening','commentary'] if piece in [1,2,3] or b.is_castling(m) else []
    if b.is_capture(m) or b.gives_check(m):return ['commentary']
    if piece==1:return ['pawns']
    if piece in [2,3]:return ['positional','choices']
    if piece==4 or b.is_castling(m):return ['strategy','choices']
    return ['choices']

def run():
    rng=random.Random(20261218)
    denied=blocked()
    for _,r,_ in corpus():
        denied.update(['game:'+r['group'],'fen:'+r['position']])
    counts=Counter()
    rows=[]
    with PGN.open('rb') as source,zstandard.ZstdDecompressor().stream_reader(source) as stream:
        text=io.TextIOWrapper(stream,encoding='utf-8-sig')
        for i in range(22000):
            game=chess.pgn.read_game(text)
            if game is None:break
            h=game.headers
            if game.errors or h.get('Termination')!='Normal' or h['Result']=='*' or 'FEN' in h:continue
            gid=h['Site'].split('/')[-1]
            if 'game:'+gid in denied:continue
            b=game.board()
            moves=list(game.mainline_moves())
            if len(moves)<20:continue
            opts=[]
            for j,m in enumerate(moves):
                if b.is_game_over():break
                elo=h.get('WhiteElo' if b.turn else 'BlackElo','')
                if elo.isdigit() and j<len(moves)-1:
                    band=0 if int(elo)<1450 else 1 if int(elo)<1800 else 2
                    for a in category(b,m):
                        key=(a,'w' if b.turn else 'b',band)
                        if counts[key]<65:
                            opts.append((counts[key]+rng.random()*5,key,j,int(elo)))
                b.push(m)
            if len(b.move_stack)!=len(moves):continue
            for _,key,j,elo in sorted(opts):
                board=chess.Board()
                for m in moves[:j]:board.push(m)
                token='fen:'+pos(board)
                if token in denied:continue
                counts[key]+=1
                denied.update([token,'game:'+gid])
                rows.append(dict(area=key[0],side=key[1],band=key[2],elo=elo,game=gid,ply=j,
                    fen=board.fen(),result=h['Result'],moves=[m.uci() for m in moves]))
                break
            if i%500==0:
                print(i,len(rows),min(counts.values(),default=0),flush=True)
                save(ROOT/'pool_partial.json',rows)
            if len(rows)==65*48:break
    save(ROOT/'games.json',rows)
    save(ROOT/'source.json',dict(url='https://database.lichess.org/standard/'+PGN.name,sha256=hashlib.sha256(PGN.read_bytes()).hexdigest(),scanned=i+1,counts={str(k):v for k,v in counts.items()}))
    print(len(rows),counts)

if __name__=='__main__':run()

