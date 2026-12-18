"""Small out-of-domain diagnostic. No updates to the corpus or the weights."""
import chess
import chess.engine
from .preflight import ROOT,ask,save
from .test_stockfish import engine_path, pack
from .analysis import OPTIONS
from .iterations import search
from .coach.facts import facts_line
from .balanced import student_messages
import json

MOVES="e4 e5 Nf3 Nc6 Bb5 a6".split()


def probe():
    board=chess.Board()
    results=[]
    with chess.engine.SimpleEngine.popen_uci(str(engine_path()),timeout=120) as engine:
        engine.configure(OPTIONS)
        for san in MOVES:
            played=board.parse_san(san)
            lines=search(engine,board,180000,3,None)
            high=[pack(line,board,board.turn) for line in lines]
            for line,item in zip(lines,high):
                item["incomplete"]=line["iteration"]["incomplete"]
            info=search(engine,board,180000,1,played)[0]
            actual=pack(info,board,board.turn)
            actual["incomplete"]=info["iteration"]["incomplete"]
            # No score differences between dissimilar search types.
            ev=facts_line(board,[played.uci()],"P")[0]
            entry=dict(played=san,side="White" if board.turn else "Black",history=[m.uci() for m in board.move_stack],
                fen=board.fen(),engine=engine.id,ranked=high,actual=actual,event=ev)
            results.append(entry)
            board.push(played)
    save(ROOT/"opening_search.json",results)


def run():
    import urllib.request
    from .preflight import local,generate
    model=next(m for m in local("tags")["models"] if m["name"]==generate.MODEL)
    assert model["digest"].startswith("56671c2ab938")
    results=json.loads((ROOT/"opening_search.json").read_bytes())
    schema=dict(type="object",properties={"commentary":{"type":"string","maxLength":380},
               "coaching":{"type":"string","maxLength":380}},required=["commentary","coaching"],additionalProperties=False)
    for i,rec in enumerate(results):
        path=ROOT/f"opening_{i+1}.json"
        if path.exists():
            continue
        before=chess.Board(rec["fen"])
        move=before.parse_san(rec["played"])
        after=before.copy()
        after.push(move)
        def controls(b):
            return {chess.square_name(s):sorted(chess.square_name(x) for x in b.attacks(s))
                    for s in b.piece_map() if b.color_at(s)==before.turn}
        def pieces(b):
            return {chess.square_name(s):p.unicode_symbol() for s,p in b.piece_map().items()}
        evidence=dict(history=MOVES[:i],side=rec["side"],played=rec["played"],
            before=pieces(before),after=pieces(after),mover=chess.piece_name(before.piece_type_at(move.from_square)),
            controls_before=controls(before),controls_after=controls(after),
            legal_reply_count=rec["event"]["replies"],capture=rec["event"]["capture"],
            check=after.is_check(),reply_example=rec["actual"]["san"][1:3])
        messages=[dict(role="system",content="You are explaining an actual game to a club player. Commentary is one sentence about what the move just changed. Coaching is one sentence about its purpose or a practical next plan. Use the supplied board evidence. Controls are geometric. Do not invent events, give evaluations or assume a reply was played. No move is forced unless there is just one legal reply."),
                  dict(role="user",content=json.dumps(evidence,ensure_ascii=False))]
        response=ask(messages,schema)
        save(path,dict(model=model["digest"],messages=messages,**response))
        print(rec["played"],ascii(response["raw"]),flush=True)


if __name__=="__main__":
    if not (ROOT/"opening_search.json").exists():
        probe()
    run()
