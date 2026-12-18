"""Token counting only. Reproduce the starter's exact assistant-only encoding."""
import json
import statistics
from .preflight import ROOT,MODEL,REV,corpus,save,check


def encode(tok,row):
    msgs=row["messages"]
    prompt=tok.apply_chat_template(msgs[:2],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    prefix=tok.encode(prompt,add_special_tokens=False)
    end=tok.convert_tokens_to_ids("<|im_end|>")
    check(end is not None and tok.convert_ids_to_tokens(end)=="<|im_end|>","end token")
    target=tok.encode(msgs[2]["content"],add_special_tokens=False)+[end]
    check(tok.decode(target[:-1],skip_special_tokens=False)==msgs[2]["content"],"target round trip")
    return prefix,target


def measure(tok,dest):
    lengths=[]
    for uid,row,log in corpus():
        x,y=encode(tok,row)
        lengths.append(dict(uid=uid,prompt=len(x),answer=len(y),total=len(x)+len(y)))
    stats={}
    for key in ("prompt","answer","total"):
        values=sorted(m[key] for m in lengths)
        stats[key]=dict(min=values[0],median=statistics.median(values),p95=values[189],max=values[-1],
                      longest=max(lengths,key=lambda r:r[key])["uid"])
    stats["above_cap"]={str(cap):sum(m["total"]>cap for m in lengths) for cap in [1536,2048,2560,3072,4096]}
    stats["mean_total"]=statistics.mean(m["total"] for m in lengths)
    save(ROOT/dest,dict(stats=stats,revision=REV,rows=lengths))
    print(stats)


if __name__=="__main__":
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    measure(tok,"lengths.json")
