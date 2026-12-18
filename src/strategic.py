"""Strategic facts from legal positions. Geometric attacks do not imply legal captures."""
import chess
from collections import Counter
sq=chess.square_name
file=chess.square_file
rank=chess.square_rank
CENTER=[chess.D4,chess.E4,chess.D5,chess.E5]
def label(b,s):
    return chess.piece_name(b.piece_type_at(s))+' on '+sq(s)

def structure(b,c):
    own=b.pieces(1,c)
    opp=b.pieces(1,not c)
    counts=Counter(map(file,own))
    def passed(p):
        return not any(abs(file(q)-file(p))<=1 and (rank(q)-rank(p))*(1 if c else -1)>0 for q in opp)
    king=b.king(c)
    shield=[sq(s) for s in own if chess.square_distance(s,king)==1 and (rank(s)-rank(king))==(1 if c else -1)]
    openfiles=[chess.FILE_NAMES[f] for f in range(8) if not counts[f] and not any(file(o)==f for o in opp)]
    mobility=b.copy(stack=False)
    if mobility.turn!=c:
        mobility.turn=c
        mobility.ep_square=None
    # Never count moves from a hypothetical side when its opponent is already checked.
    return dict(passed=[sq(p) for p in own if passed(p)],
                isolated=[sq(p) for p in own if not counts[file(p)-1] and not counts[file(p)+1]],
                doubled=[chess.FILE_NAMES[f] for f in counts if counts[f]>1],
                open_files=openfiles,king=sq(king),pawn_shield=shield,
                home_minors=[sq(s) for s in b.pieces(2,c)|b.pieces(3,c) if rank(s)==(0 if c else 7)],
                center={sq(p):len(b.attackers(c,p)) for p in CENTER},
                legal_mobility=mobility.legal_moves.count() if mobility.is_valid() else None)

def features(b,m):
    if not b.is_valid() or m not in b.legal_moves:raise ValueError("illegal position or move")
    c=b.turn
    start,end=m.from_square,m.to_square
    a=b.copy()
    a.push(m)
    def contacts(board,color):
        return {(sq(i),label(board,j)) for i in board.piece_map() if board.color_at(i)==color
                for j in board.attacks(i) if board.piece_at(j) and board.color_at(j)!=color}
    def reach(board,s):
        return {sq(j) for j in board.attacks(s) if board.color_at(j)!=c}
    paths=[]
    for i in b.piece_map():
        if i==start or b.color_at(i)!=c or b.piece_type_at(i) not in [3,4,5] or a.piece_at(i)!=b.piece_at(i):continue
        for j in sorted(a.attacks(i)-b.attacks(i)):
            if chess.between(i,j)&chess.BB_SQUARES[start]:
                paths.append([label(b,i),sq(j)])
    own=structure(a,c)
    enemy=structure(a,not c)
    controls=a.attacks(end)
    targets=[label(a,j) for j in controls if a.color_at(j)==(not c)]
    outpost=(a.piece_type_at(end)==2 and any(a.piece_type_at(s)==1 for s in a.attackers(c,end))
           and not any(abs(file(s)-file(end))==1 and (rank(s)-rank(end))*(1 if c else -1)>0 for s in a.pieces(1,not c)))
    return dict(side="White" if c else "Black",san=b.san(m),piece=chess.piece_name(b.piece_type_at(start)),
        origin=sq(start),destination=sq(end),capture="pawn" if b.is_en_passant(m) else chess.piece_name(b.piece_type_at(end)) if b.is_capture(m) else None,
        castle=b.is_castling(m),check=a.is_check(),in_check=b.is_check(),mate=a.is_checkmate(),
        before=structure(b,c),after=own,opponent=enemy,
        new_contacts=sorted(contacts(a,c)-contacts(b,c)),lost_contacts=sorted(contacts(b,c)-contacts(a,c)),
        targets=targets,guards=[label(a,j) for j in controls if a.color_at(j)==c and a.piece_type_at(j)!=6],
        gains=sorted(reach(a,end)-reach(b,start)),opened=paths,central=[sq(j) for j in CENTER if j in controls],
        reachable=[len(reach(b,start)),len(reach(a,end))],pawn_supported_outpost=outpost,
        loose=[label(a,s) for s in a.piece_map() if a.color_at(s)==c and a.piece_type_at(s)!=6 and a.is_attacked_by(not c,s) and not a.is_attacked_by(c,s)],
        weak_central_candidates=[sq(j) for j in CENTER if not any(a.piece_type_at(s)==1 for s in a.attackers(c,j)) and a.is_attacked_by(not c,j)],
        legal_captures_of_mover=[a.san(x) for x in a.legal_moves if a.is_capture(x) and (x.to_square==end or a.is_en_passant(x))])

