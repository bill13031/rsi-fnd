"""Reproduce historical REASON -> JUDGE plus raw-media DIRECT control."""
import argparse
import json
from pathlib import Path

from .base import REASON, JUDGE, DIRECT, canonical, parse, parse_reasoning, invoke, open_cache, evaluate
from .factor_cache import add_common, setup, client_for, media
from .inputs import normalize

OPERATIONS = {"reasoning":"reasoning","judge":"judge/base","direct":"direct"}

def prediction(row, mode="judge"):
    return (row.get(mode, {}).get("output") or {}).get("prediction")

def labels_for(samples,a):
    mapping=json.loads(a.label_map)
    return {s["video_id"]:normalize(mapping[str(s[a.label_field])]) for s in samples}

def load_traces(path,labels,dataset):
    rows={}
    with open(path,encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r=json.loads(line)
            sid=str(r["video_id"])
            if sid not in labels:
                continue
            if sid in rows:
                raise ValueError("Duplicate trace ID: "+sid)
            if normalize(r["label"])!=labels[sid]:
                raise ValueError("Trace label mismatch: "+sid)
            r["video_id"]=sid
            r["label"]=labels[sid]
            for mode,op in OPERATIONS.items():
                item=r.get(mode,{})
                if item.get("key") and json.loads(item["key"])!=[dataset,sid,op]:
                    raise ValueError("Trace operation identity mismatch: "+sid+"/"+mode)
                if item.get("output") is not None:
                    if mode=="reasoning":
                        parse_reasoning(canonical(item["output"]))
                    else:
                        parse(canonical(item["output"]),True)
            rows[sid]=r
    return rows

def import_traces(db,rows,dataset):
    # Explicitly supplied historical traces are authoritative for selected samples.
    # Refuse conflicting cache entries rather than silently changing their results.
    with db:
        for sid,r in rows.items():
            for mode,op in OPERATIONS.items():
                item=r.get(mode,{})
                if item.get("output") is None:
                    continue
                key=canonical([dataset,sid,op])
                existing=db.execute("SELECT value FROM operation_cache WHERE key=?",(key,)).fetchone()
                if existing and json.loads(existing[0]).get("output")!=item["output"]:
                    raise ValueError("Trace/cache conflict for "+key+"; use a separate cache")
                value={k:v for k,v in item.items() if k not in ("key","cache_hit","provenance_mismatch","input_not_rechecked")}
                db.execute("INSERT OR IGNORE INTO operation_cache VALUES (?,?)",(key,canonical(value)))

def run_sample(db,client,cfg,sample,direct=True):
    sid=sample["video_id"]
    prepared=None
    def items():
        nonlocal prepared
        if prepared is None:
            prepared=media(sample,cfg)
        return prepared
    reasoning=invoke(db,client,cfg,REASON,items,sample_id=sid,
                     operation_id="reasoning",validator=parse_reasoning)
    row={"video_id":sid,"reasoning":reasoning}
    if reasoning["output"] is not None:
        row["judge"]=invoke(db,client,cfg,JUDGE,[{"type":"text","text":canonical(reasoning["output"])}],
                            True,sample_id=sid,operation_id="judge/base")
    else:
        row["judge"]={"output":None,"error":"Invalid reasoning"}
    if direct:
        row["direct"]=invoke(db,client,cfg,DIRECT,items,True,sample_id=sid,operation_id="direct")
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_common(p,require_factors=False)
    p.set_defaults(max_tokens=1024)
    p.add_argument("--label-map",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--import-traces")
    p.add_argument("--direct",action="store_true",help="Compatibility flag; direct control is enabled by default")
    p.add_argument("--no-direct",action="store_true")
    p.add_argument("--overwrite-cache",action="append",default=[])
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    samples,_,cfg=setup(a)
    labels=labels_for(samples,a)
    cfg["overwrite_cache"]=a.overwrite_cache
    imported=load_traces(a.import_traces,labels,a.dataset) if a.import_traces else {}
    print(canonical({"samples":len(samples),"historical_rows":len(imported)}))
    if a.dry_run:
        return
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    if a.import_traces and Path(a.import_traces).resolve()==(out/"traces.jsonl").resolve():
        raise ValueError("Use a different output directory from imported traces")
    manifest={"config":{k:v for k,v in cfg.items() if k!="overwrite_cache"},
              "labels":labels,"reason":REASON,"judge":JUDGE,"direct":None if a.no_direct else DIRECT}
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise ValueError("Run configuration changed; choose a new output directory")
    mp.write_text(canonical(manifest),encoding="utf-8")
    db=open_cache(a.cache)
    try:
        import_traces(db,imported,a.dataset)
        client=client_for(cfg)
        rows=[]
        with (out/"traces.jsonl").open("w",encoding="utf-8") as f:
            for s in samples:
                r=run_sample(db,client,cfg,s,not a.no_direct)
                r["label"]=labels[s["video_id"]]
                rows.append(r)
                f.write(canonical(r)+"\n")
                f.flush()
                print(s["video_id"],prediction(r),flush=True)
        metrics={"judge":evaluate(rows,"judge")}
        if not a.no_direct:
            metrics["direct"]=evaluate(rows,"direct")
        (out/"metrics.json").write_text(canonical(metrics),encoding="utf-8")
        print(canonical(metrics))
    finally:
        db.close()

if __name__=="__main__":
    main()
