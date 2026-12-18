"""Frozen independent game partitions, local evaluation only."""
import json,hashlib
from pathlib import Path
import chess
from .expand import blocked
from .splits import OUT
from .v2_games import pos
from .test_stockfish import save
V=OUT/'v3'
OLD=OUT/'v2'
TRAIN=OLD/'release_v2/train_v2.jsonl'
def read(p):return [json.loads(l) for l in p.read_bytes().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def exclusions():
    deny=blocked()
    assert sha(TRAIN)=='9dbc4f3aa11ba38092c039b83b568ab4e2d8cff6fd09f81299886d7b75e4a925'
    for path in [TRAIN,OLD/'release_1000/train_1000.jsonl',OLD/'strategic_dev_100/dev_100.jsonl',OUT/'colab_bundle_v1/dev_eval_21.jsonl']:
        for r in read(path):deny.update(['game:'+r['group'],'fen:'+r['position']])
    return deny
def sample():
    V.mkdir(exist_ok=True)
    path=V/'games.json'
    if path.exists():return json.loads(path.read_bytes())
    deny=exclusions()
    groups={'evaluation':[],'blind':[],'pilot':[],'extension':[]}
    seen=set()
    for r in json.loads((OLD/'games.json').read_bytes()):
        g=r['game']
        if 'game:'+g in deny or g in seen:continue
        moves=r['moves']
        if len(moves)<22 or len(moves)>130:continue
        key=' '.join(moves[:10])
        if key in seen:continue
        if len(groups['evaluation'])<3 and 22<=len(moves)<=33 and moves[0] not in [x['moves'][0] for x in groups['evaluation']]:part='evaluation'
        elif len(groups['blind'])<20:part='blind'
        elif len(groups['pilot'])<50:part='pilot'
        elif len(groups['extension'])<100:part='extension'
        else:continue
        b=chess.Board()
        for u in moves:b.push_uci(u)
        groups[part].append(r)
        seen.update([key,g])
        if sum(map(len,groups.values()))==173:break
    assert list(map(len,groups.values()))==[3,20,50,100]
    save(path,groups)
    return groups

