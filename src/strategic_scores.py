"""Join assistant-authored rubric scores to raw responses and validate the run."""
import csv,statistics as st,html
from collections import Counter
from .strategic_eval import DEST,DATA,HASH,MODEL,OPTS,prompts,digest,json,hashlib,read
from .strategic_dev import sha,dump

def metrics(rows):
    times=sorted(x['seconds'] for x in rows)
    return dict(n=len(rows),passed=sum(x['passed'] for x in rows),critical=sum(x['critical_error'] for x in rows),
        factual_full=sum(x['facts']==2 for x in rows),mode_full=sum(x['fit']==2 for x in rows),
        mean=round(st.mean(x['total'] for x in rows),3),median_s=round(st.median(times),2),
        p95_s=round(times[(95*len(times)+99)//100-1],2),seconds=round(sum(times),2))

def run():
    manual=(DEST/'manual.tsv').read_text(encoding='utf-8-sig').splitlines()
    meta=json.loads((DATA/'manifest.json').read_bytes())
    for name,h in meta['sha256'].items():assert sha(DATA/name)==h
    dev=read(DATA/'dev_100.jsonl')
    inputs=prompts()
    assert len(manual)==len(inputs)==len(dev)==len(list((DEST/'raw').glob('*.json')))==100
    scores=[]
    for prompt,ref,line in zip(inputs,dev,manual):
        uid,code,note=line.split('\t')
        assert uid==prompt['uid'] and ref['messages'][:2]==prompt['messages']
        raw=json.loads((DEST/'raw'/(uid+'.json')).read_bytes())
        assert raw['model']==MODEL and raw['model_digest']==HASH and raw['uid']==uid and raw['mode']==prompt['mode']
        assert raw['options']==OPTS and raw['think'] is False and raw['prompt']==digest(prompt['messages'])
        assert raw['raw'].strip() and code[3] in 'YN' and len(code)==4 and note
        f,m,c=map(int,code[:3])
        assert max(f,m)<=2 and c<=1
        critical=code[3]=='Y'
        passed=f==2 and f+m+c>=4 and not critical
        scores.append(dict(uid=uid,mode=prompt['mode'],facts=f,fit=m,clarity=c,total=f+m+c,critical_error=critical,
            passed=passed,notes=note,seconds=raw['seconds'],reason=raw['reason'],answer=raw['raw'],
            reference=ref['messages'][2]['content'],position=ref['position'],raw_sha256=sha(DEST/'raw'/(uid+'.json'))))
    dump(DEST/'scored.jsonl',scores)
    with (DEST/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow((DATA/'score_template.csv').read_text(encoding='utf-8-sig').splitlines()[0].split(',')+['total','passed','seconds'])
        for x in scores:writer.writerow([x[k] for k in ('uid','mode','facts','fit','clarity','critical_error','notes','total','passed','seconds')])
    groups={mode:metrics([x for x in scores if x['mode']==mode]) for mode in meta['modes']}
    assert all(x['n']==20 for x in groups.values())
    report=dict(model=MODEL,digest=HASH,options=OPTS,thinking=False,overall=metrics(scores),by_mode=groups,
        macro_pass_pct=sum(x['passed'] for x in groups.values()),stops=Counter(x['reason'] for x in scores),
        score_sha256=sha(DEST/'scores.csv'),prompts_sha256=sha(DATA/'prompts_only.jsonl'))
    (DEST/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report)
    esc=html.escape
    parts=['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chess Coach v1 | Strategic evaluation</title><style>body{max-width:850px;margin:4vw auto;padding:0 16px;background:#f7f7f1;color:#1b332d;font:17px/1.5 system-ui}h1{line-height:1.1}summary{cursor:pointer;font-weight:650}details{background:white;margin:10px 0;padding:15px;border-left:5px solid #dcaf61}.pass{border-color:#26886a}.critical{border-color:#b94437}code{overflow-wrap:anywhere}table{width:100%;font-size:.9em;text-align:left}td,th{padding:5px;border-bottom:1px solid #ddd}p{white-space:pre-line}button{padding:.55em;margin:.25em}</style>
<h1>Chess Coach v1</h1><p>100 strategic positions · One unassisted answer each · Assistant review</p>
<table><tr><th>Mode<th>Passed<th>Mean / 5<th>Critical<th>Median</tr>''']
    for name,g in list(groups.items())+[('Overall',report['overall'])]:
        parts.append(f"<tr><td>{name}<td>{g['passed']}/{g['n']}<td>{g['mean']}<td>{g['critical']}<td>{g['median_s']} s</tr>")
    parts.append("""</table><p>A pass requires 4/5, full factual credit and no critical error. Scores are judgments on these positions. The reviewer knew the model identity. Tactical JSON screening uses a different test.</p>
<button onclick="filterRows('')">All</button><button onclick="filterRows('critical')">Critical</button><button onclick="filterRows('pass')">Passed</button><button onclick="filterRows('other')">Other misses</button>
<script>function filterRows(kind){document.querySelectorAll('details').forEach(d=>d.hidden=!!kind&&d.className!==kind)}</script>""")
    for x in scores:
        kind='critical' if x['critical_error'] else 'pass' if x['passed'] else 'other'
        parts.append(f"""<details class="{kind}"><summary>{x['uid']} · {x['mode']} · {x['total']}/5 · {kind}</summary>
        Facts {x['facts']}/2 · Mode {x['fit']}/2 · Clarity {x['clarity']}/1
        <p>{esc(x['notes'])}</p><b>Model</b><p>{esc(x['answer'])}</p><b>Reference</b><p>{esc(x['reference'])}</p><code>{esc(x['position'])}</code></details>""")
    (DEST/'review.html').write_text('\n'.join(parts),encoding='utf8')
if __name__=='__main__':run()
