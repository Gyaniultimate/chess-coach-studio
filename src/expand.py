"""Full database stratified reservoir, isolated from the old split. CPU only."""
import argparse
import csv
import hashlib
import io
import json
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import chess.engine
import zstandard

from . import position_sampler as sampler
from .analysis import Ledger, OPTIONS, analyse
from .puzzle_validation import validate, validate_row, check
from .splits import OUT, local_keys, external, STARTER
from .test_stockfish import engine_path, save

ROOT=OUT/"expansion_200"
THEMES=sampler.THEMES
SEED=20261218


def blocked():
    sets, hashes, _=external(STARTER)
    manifest=json.loads((OUT/"split_42/manifest.json").read_bytes())
    rows,report=validate()
    check(report["sha256"]==manifest["sample"] and hashes==manifest["starter"],"split changed")
    return set.union(*sets.values(),*(local_keys(row) for row in rows))


def sample():
    ROOT.mkdir(exist_ok=True)
    target=ROOT/"pool.json"
    if target.exists():
        return json.loads(target.read_bytes())
    rng=random.Random(SEED)
    groups=defaultdict(list)
    counts=Counter()
    reasons=Counter()
    seen=blocked()
    with sampler.INPUT_FILE.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        for n,row in enumerate(csv.DictReader(io.TextIOWrapper(stream,encoding="utf-8-sig")),1):
            try:
                tags=row["Themes"].split()
                possibles=[t for t in THEMES if t in tags]
                if not possibles:
                    reasons["theme"]+=1
                    continue
                rating=int(row["Rating"])
                if not 800<=rating<=2400 or int(row["Popularity"])<80 or int(row["NbPlays"])<100 or int(row["RatingDeviation"])>100 or not 4<=len(row["Moves"].split())<=8:
                    reasons["filters"]+=1
                    continue
                theme=min(possibles,key=lambda t:("zugzwang","smotheredMate","interference","quietMove","clearance","deflection","pin","fork").index(t))
                key=(theme,0 if rating<1400 else 1 if rating<1800 else 2)
                counts[key]+=1
                pool=groups[key]
                cap=180 if theme=="zugzwang" else 85
                idx=rng.randrange(counts[key]) if len(pool)>=cap else len(pool)
                if idx<cap:
                    if idx==len(pool):
                        pool.append(row)
                    else:
                        pool[idx]=row
            except (KeyError,ValueError):
                reasons["bad row"]+=1
    result={t:[] for t in THEMES}
    for key,pool in sorted(groups.items()):
        for raw in pool:
            try:
                row=sampler.extract_puzzle(raw)
                if not row:
                    reasons["invalid or duplicate"]+=1
                    continue
                row["primary_theme"]=key[0]
                validate_row(row)
                tokens=local_keys(row)
                if seen & tokens:
                    reasons["overlap"]+=1
                    continue
                seen.update(tokens)
                result[key[0]].append(row)
            except (KeyError,ValueError,IndexError):
                reasons["invalid"]+=1
    for theme,rows in result.items():
        rng.shuffle(rows)
        if theme=="zugzwang":
            rows.sort(key=lambda x:len(chess.Board(x["fen"]).piece_map())>9)
    stats=dict(seed=SEED,scanned=n,exclusions=reasons,qualified={str(k):v for k,v in counts.items()},
               pool={k:len(v) for k,v in result.items()},assignment="train candidates only",
               input_sha256=hashlib.sha256(sampler.INPUT_FILE.read_bytes()).hexdigest())
    print(stats,flush=True)
    save(ROOT/"sampling.json",stats)
    save(target,result)
    return result


def usable(row,rec):
    high=rec["rounds"][-1]
    return (not rec["issues"] and "C" in high and high["ranked"][0]["pv"][0]==row["solution_uci"][0]
            and (rec["choice_cp"] is None or rec["choice_cp"]>=30))


def batch(pool,quota,workers):
    path=engine_path()
    config=json.loads((OUT/"batch_6eac0652d76e84e2/manifest.json").read_bytes())["config"]
    check(hashlib.sha256(path.read_bytes()).hexdigest()==config["sha256"],"engine changed")
    folder=ROOT/"searches"
    folder.mkdir(exist_ok=True)
    import threading
    lock=threading.Lock()
    queue={t:iter(pool[t]) for t in THEMES}
    good=Counter()
    active=Counter()
    tried=Counter()
    def worker(index):
        with chess.engine.SimpleEngine.popen_uci(str(path),timeout=120) as e:
            e.configure(OPTIONS)
            check(e.id==config["engine"],"engine identity")
            ledger=Ledger(ROOT/f"cache{index}.sqlite",e,config)
            with closing(ledger.db):
                while True:
                    with lock:
                        options=[t for t in queue if good[t]+active[t]<quota]
                        if not options:
                            return
                        t=min(options,key=lambda k:(good[k]+active[k],tried[k]))
                        row=next(queue[t],None)
                        if row is None:
                            del queue[t]
                            continue
                        tried[t]+=1
                        active[t]+=1
                    file=folder/(row["puzzle_id"]+".json")
                    if file.exists():
                        rec=json.loads(file.read_bytes())
                    else:
                        start=time.perf_counter()
                        try:
                            rec=analyse(ledger.probe,row)
                        except (ValueError,TimeoutError,chess.engine.EngineError) as exc:
                            rec={"issues":[str(exc)],"rounds":[{}]}
                        rec["seconds"]=time.perf_counter()-start
                        save(file,rec)
                    with lock:
                        active[t]-=1
                        if usable(row,rec):
                            good[t]+=1
                        if sum(tried.values())%25==0:
                            print(dict(good),sum(tried.values()),flush=True)
    save(ROOT/"engine.json",config)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(worker,range(workers)))
    print(good,tried)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--quota",type=int,default=0)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    pool=sample()
    if args.quota:
        batch(pool,args.quota,args.workers)
