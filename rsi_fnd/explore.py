"""Label-guided development exploration; resulting coverage is not test accuracy."""
import argparse
import json
import math
import random
from pathlib import Path

from .base import DIRECT, canonical, digest, invoke, open_cache
from .factor_cache import add_common, setup, client_for, media, analyze, read_reason, operation
from .pilot import sample_combo
from .run_base import labels_for, load_traces, prediction

def combinations(factors,sizes,alpha,count,seed):
    rng=random.Random(seed)
    seen=set()
    result=[]
    # Balanced size schedule, unique subsets, bounded duplicate retries.
    for k in sizes:
        if not 1<=k<=len(factors):
            raise ValueError("Invalid combination size")
    for i in range(count*50):
        if len(result)>=count:
            break
        k=sizes[i%len(sizes)]
        combo=sample_combo(factors,k,alpha,rng)
        identity=tuple(combo)
        if identity not in seen:
            result.append(combo)
            seen.add(identity)
    return result

def classify(row,attempts):
    if prediction(row)==row["label"]:
        return "base_correct"
    if any(prediction({"judge":a["judge"]})==row["label"] for a in attempts):
        return "factor_repaired"
    return "unresolved"

def explore_sample(db,client,cfg,sample,row,factors,plan,include_base=True,
                   precompute=True,stop_on_success=True):
    if classify(row,[])=="base_correct":
        return {**row,"category":"base_correct","attempts":[]}
    sid=sample["video_id"]
    prepared=None
    analyses={}
    def items():
        nonlocal prepared
        if prepared is None:
            prepared=media(sample,cfg)
        return prepared
    def get_factor(fid):
        if fid not in analyses:
            analyses[fid]=analyze(db,client,cfg,sample,factors[fid],items)
        return analyses[fid]
    if precompute:
        for fid in factors:
            get_factor(fid)
    attempts=[]
    for combo in plan:
        results=[get_factor(fid) for fid in combo]
        missing=[fid for fid,r in zip(combo,results) if r["output"] is None]
        if missing:
            attempts.append({"factor_ids":combo,"judge":{"output":None,"error":"Invalid factor analysis"},"missing_factors":missing})
            continue
        payload={"factor_analyses":[{"factor_id":fid,"question":factors[fid]["question"],
                                   "reasoning":r["output"]["reasoning"]} for fid,r in zip(combo,results)]}
        if include_base:
            payload["initial_analysis"]=row["reasoning"]["output"]
        # A different evidence subset is a distinct operation; no model/call
        # parameters participate in the persistent cache key.
        op="explore/direct/"+("augment" if include_base else "replace")+"/"+digest(combo)
        result=invoke(db,client,cfg,DIRECT,[{"type":"text","text":canonical(payload)}],True,
                      sample_id=sid,operation_id=op)
        attempts.append({"factor_ids":combo,"judge":result})
        if stop_on_success and result["output"] and result["output"]["prediction"]==row["label"]:
            break
    category=classify(row,attempts)
    successful=[i for i,a in enumerate(attempts) if prediction({"judge":a["judge"]})==row["label"]]
    return {**row,"category":category,"attempts":attempts,"successful_attempts":successful,
            "factor_cache":{fid:{"key":r["key"],"cache_hit":r["cache_hit"],
                                  "valid":r["output"] is not None} for fid,r in analyses.items()}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_common(p)
    p.set_defaults(max_tokens=1024)
    p.add_argument("--label-map",required=True)
    p.add_argument("--traces",required=True,help="Historical or run_base traces.jsonl")
    p.add_argument("--output",required=True)
    p.add_argument("--sizes",default="3,5,10")
    p.add_argument("--alpha",type=float,default=0.5)
    p.add_argument("--combinations",type=int,default=10)
    p.add_argument("--scope",choices=["global","sample"],default="global")
    p.add_argument("--factor-only",action="store_true",help="Replace instead of augment original reasoning")
    p.add_argument("--lazy",action="store_true",help="Only analyze factors in attempted subsets")
    p.add_argument("--no-early-stop",action="store_true")
    p.add_argument("--overwrite-cache",action="append",default=[])
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    samples,factors,cfg=setup(a)
    labels=labels_for(samples,a)
    rows=load_traces(a.traces,labels,a.dataset)
    if set(rows)!=set(labels):
        raise ValueError("Missing baseline traces for selected sample IDs")
    invalid=[sid for sid,r in rows.items() if prediction(r) not in ("real","fake")
             or r.get("reasoning",{}).get("output") is None]
    if invalid:
        raise ValueError("Invalid baseline traces; complete run_base first: "+str(invalid[:5]))
    sizes=list(dict.fromkeys(int(x) for x in a.sizes.split(",")))
    if not sizes or a.combinations<1 or not math.isfinite(a.alpha) or a.alpha<0:
        p.error("Invalid exploration budget")
    global_plan=combinations(factors,sizes,a.alpha,a.combinations,a.seed)
    if not global_plan:
        p.error("No combinations")
    cfg["overwrite_cache"]=[operation(x) if x in factors else x for x in a.overwrite_cache]
    wrong=sum(prediction(r)!=r["label"] for r in rows.values())
    print(canonical({"samples":len(samples),"base_correct":len(samples)-wrong,
                     "base_wrong":wrong,"max_factor_pairs":wrong*len(factors),
                     "max_combination_calls":wrong*a.combinations,"global_plan":global_plan}),flush=True)
    if a.dry_run:
        return
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    if Path(a.traces).resolve()==(out/"traces.jsonl").resolve():
        raise ValueError("Use a separate exploration output directory")
    manifest={"args":{k:v for k,v in vars(a).items() if k!="overwrite_cache"},
              "traces_hash":digest(rows),"factors":factors,"global_plan":global_plan,"judge":DIRECT}
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise ValueError("Experiment changed; choose a new output directory")
    mp.write_text(canonical(manifest),encoding="utf-8")
    db=open_cache(a.cache)
    try:
        client=client_for(cfg)
        results=[]
        with (out/"traces.jsonl").open("w",encoding="utf-8") as f:
            for s in samples:
                sid=s["video_id"]
                plan=global_plan if a.scope=="global" else combinations(
                    factors,sizes,a.alpha,a.combinations,int(digest([a.seed,sid])[:16],16))
                result=explore_sample(db,client,cfg,s,rows[sid],factors,plan,
                                      not a.factor_only,not a.lazy,not a.no_early_stop)
                results.append(result)
                f.write(canonical(result)+"\n")
                f.flush()
                print(sid,result["category"],len(result["attempts"]),flush=True)
        counts={}
        for category in ("base_correct","factor_repaired","unresolved"):
            selected=[r for r in results if r["category"]==category]
            counts[category]=len(selected)
            with (out/(category+".jsonl")).open("w",encoding="utf-8") as f:
                for r in selected:
                    f.write(canonical(r)+"\n")
        n=len(results)
        stats={"samples":n,**counts,"base_accuracy":counts["base_correct"]/n,
               "oracle_repair_rate":counts["factor_repaired"]/wrong if wrong else None,
               "oracle_coverage":(counts["base_correct"]+counts["factor_repaired"])/n,
               "attempts":sum(len(r["attempts"]) for r in results),
               "invalid_attempts":sum(prediction({"judge":x["judge"]}) is None for r in results for x in r["attempts"]),
               "actual_factor_calls":sum(not x["cache_hit"] for r in results for x in r.get("factor_cache",{}).values()),
               "actual_judge_calls":sum(not x["judge"]["cache_hit"] for r in results for x in r["attempts"] if "cache_hit" in x["judge"])}
        (out/"metrics.json").write_text(canonical(stats),encoding="utf-8")
        print(canonical(stats))
    finally:
        db.close()

if __name__=="__main__":
    main()
