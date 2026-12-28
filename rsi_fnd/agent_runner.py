"""Run the single Agent with append-only per-sample traces and optional offline metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from .agent import FNDAgent, RUNTIME, make_runtime_view
from .agent_capabilities import load_capabilities
from .base import canonical, digest, evaluate, open_cache
from .factor_cache import add_common, client_for, setup
from .inputs import normalize
from .pilot import paired


class TraceStore:
    """Latest-row-wins reads; every append is immediately flushed and optionally fsynced."""

    def __init__(self, path, fsync=True):
        self.path = Path(path)
        self.fsync = fsync
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for number, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        sid = str(row["video_id"])
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"Malformed existing trace line {number}; repair or use a new run") from exc
                    self.rows[sid] = row

    def append(self, row):
        line = canonical(row) + "\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())
        self.rows[str(row["video_id"])] = row


def sample_key(sample, index):
    if isinstance(sample, dict) and sample.get("video_id"):
        return str(sample["video_id"])
    return ("missing-id-" if isinstance(sample, dict) else "invalid-sample-") + str(index)


def sample_manifest(samples, cfg):
    ids, fingerprints = [], {}
    for index, sample in enumerate(samples, start=1):
        sid = sample_key(sample, index)
        ids.append(sid)
        try:
            fingerprints[sid] = sample_fingerprint(sample, cfg)
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            fingerprints[sid] = None
    return ids, fingerprints


def sample_fingerprint(sample, cfg):
    """Bind resume and manifests to label-free values and ordered frame bytes, not only IDs."""
    view = make_runtime_view(sample, cfg["fields"])
    frame_hashes = []
    if not cfg.get("text_only"):
        for path in view["frames"]:
            frame_hashes.append(hashlib.sha256(Path(path).read_bytes()).hexdigest())
    return digest({"values": {k: view[k] for k in cfg["fields"] if k in view},
                   "frame_hashes": frame_hashes, "text_only": cfg.get("text_only", False),
                   "max_frames": cfg["max_frames"]})


def error_row(sample, exc, *, sid=None, budget=None, fingerprint=None):
    if sid is None:
        sid = str(sample.get("video_id", "unknown")) if isinstance(sample, dict) else "unknown"
    identity = {"runtime": RUNTIME, "sample_id": sid, "input_fingerprint": fingerprint,
                "error_type": type(exc).__name__, "error": str(exc), "mode": "sample_error"}
    usage = {"logical_operations": budget.logical, "actual_model_calls": budget.actual,
             "factor_attempts": 0, "cache_hits": budget.cache_hits,
             "format_retries": budget.format_retries, "usage": budget.usage} if budget else {
             "logical_operations": 0, "actual_model_calls": 0, "factor_attempts": 0,
             "cache_hits": 0, "format_retries": 0, "usage": {}}
    return {"runtime": RUNTIME, "status": "error", "sample_id": sid, "video_id": sid,
            "input_fingerprint": fingerprint, "baseline_prediction": None,
            "final_prediction": None, "prediction": None,
            "changed": False, "reason": None, "direct": None, "direct_error": None,
            "evidence_refs": [], "rejected_evidence": [], "conflicts": [], "unknowns": [],
            "counterevidence": None, "limitations": ["Sample failed; no prediction"],
            "queried_factors": [], "stop_reason": "sample_error", "bounds_closed": False,
            "revision_eligible": False, "degraded_status": True, "events": [],
            "review": None, "error": {"type": type(exc).__name__, "message": str(exc)},
            "budget_usage": usage,
            "operation_id": "agent_decision/v5/" + digest(identity), "trace_id": digest(identity)}


def run_samples(samples, agent, output, *, resume=True, retry_errors=False, fsync=True):
    store = TraceStore(Path(output) / "traces.jsonl", fsync=fsync)
    for index, sample in enumerate(samples, start=1):
        sid = sample_key(sample, index)
        fingerprint = None
        try:
            if not isinstance(sample, dict) or not sample.get("video_id"):
                raise ValueError("Missing video_id")
            sid = str(sample["video_id"])
            fingerprint = sample_fingerprint(sample, agent.cfg)
            previous = store.rows.get(sid)
            if (resume and previous is not None and previous.get("status") != "error" and
                    previous.get("input_fingerprint") != fingerprint):
                raise ValueError("Input changed for existing sample ID; use a new output directory")
        except Exception as exc:
            row = error_row(sample, exc, sid=sid, fingerprint=fingerprint)
            store.append(row)
            print(canonical({"video_id": sid, "status": "error", "saved": True,
                             "error": str(exc)}), flush=True)
            continue
        if resume and previous is not None and not (retry_errors and previous.get("status") == "error"):
            print(canonical({"video_id": sid, "status": previous.get("status"),
                             "resumed": True}), flush=True)
            continue
        try:
            row = agent.run_sample(sample)
        except Exception as exc:
            # Preserve calls made before the failure and continue with later samples.
            row = error_row(sample, exc, sid=sid, budget=getattr(agent, "last_budget", None),
                            fingerprint=fingerprint)
        row["input_fingerprint"] = fingerprint
        store.append(row)
        print(canonical({"video_id": sid, "status": row["status"],
                         "prediction": row.get("final_prediction"),
                         "stop_reason": row.get("stop_reason"), "saved": True}), flush=True)
    return store.rows


def offline_metrics(samples, rows, label_field, label_map):
    labels = [normalize(label_map[str(s[label_field])]) for s in samples]
    selected = [rows[sample_key(s, i)] for i, s in enumerate(samples, start=1)]

    def valid_prediction(row):
        if row.get("status") != "ok" or row.get("degraded_status"):
            return None
        return row.get("final_prediction")

    baseline = [{"output": {"prediction": r.get("baseline_prediction")}, "cache_hit": True,
                 "usage": {}} for r in selected]
    child = [{"output": {"prediction": valid_prediction(r)},
              "cache_hit": r.get("budget_usage", {}).get("actual_model_calls", 0) == 0,
              "usage": r.get("budget_usage", {}).get("usage", {})} for r in selected]
    adapted = [{"label": y, "agent": {"output": {"prediction": valid_prediction(r)}}}
               for y, r in zip(labels, selected)]
    comparison = paired(labels, baseline, child)
    comparison["logical_calls"] = sum(r.get("budget_usage", {}).get("logical_operations", 0)
                                      for r in selected)
    comparison["actual_calls"] = sum(r.get("budget_usage", {}).get("actual_model_calls", 0)
                                     for r in selected)
    return {"n": len(selected), "degraded": sum(r.get("degraded_status", True) for r in selected),
            "agent": evaluate(adapted, "agent"), "paired_to_direct": comparison}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common(p)
    p.add_argument("--output", required=True)
    p.add_argument("--capabilities", default=str(Path(__file__).with_name("factor_capabilities.json")))
    p.add_argument("--decision-cache", help="Defaults to OUTPUT/agent_decision_cache.sqlite")
    p.add_argument("--label-map", help="Optional offline evaluation mapping; never sent to the Agent")
    p.add_argument("--max-factor-attempts", type=int, default=6)
    p.add_argument("--max-policy-steps", type=int, default=8)
    p.add_argument("--max-rechecks", type=int, default=1)
    p.add_argument("--max-format-retries", type=int, default=1)
    p.add_argument("--max-total-inference-calls", type=int, default=16)
    p.add_argument("--no-early-stop", action="store_true")
    p.add_argument("--no-resume", action="store_true", help="Append new rows instead of skipping saved samples")
    p.add_argument("--retry-errors", action="store_true", help="Explicitly rerun previously failed samples")
    p.add_argument("--no-fsync", action="store_true", help="Faster but less crash-resistant trace writes")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    samples, factors, cfg = setup(a)
    registry_hash = digest({fid: {k: factors[fid][k] for k in
                                  ("name", "definition", "question")} for fid in sorted(factors)})
    # The frozen CSV file hash is recorded separately; semantic registry identity is explicit above.
    file_hash = hashlib.sha256(Path(a.factors).read_bytes()).hexdigest()
    capabilities = load_capabilities(a.capabilities, factors, file_hash)
    decision_cache = a.decision_cache or str(Path(a.output) / "agent_decision_cache.sqlite")
    if Path(decision_cache).resolve() == Path(a.cache).resolve():
        p.error("Decision cache must differ from FACTOR cache")
    cfg.update(max_factor_attempts=a.max_factor_attempts, max_policy_steps=a.max_policy_steps,
               max_rechecks=a.max_rechecks, max_format_retries=a.max_format_retries,
               max_total_inference_calls=a.max_total_inference_calls,
               early_stop=not a.no_early_stop, client_max_retries=0)
    sample_ids, sample_inputs = sample_manifest(samples, cfg)
    manifest = {"runtime": RUNTIME, "config": cfg, "factor_file_hash": file_hash,
                "registry_hash": registry_hash, "capabilities_hash": capabilities.config_hash,
                "sample_ids": sample_ids, "sample_inputs": sample_inputs,
                "label_map_used": bool(a.label_map)}
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    mp = out / "manifest.json"
    if mp.exists() and json.loads(mp.read_text(encoding="utf-8")) != manifest:
        p.error("Run configuration changed; use a new output directory")
    print(canonical({"samples": len(samples), "factors": len(factors),
                     "eligible": len(capabilities.eligible), "decision_cache": decision_cache,
                     "format_retries": a.max_format_retries, "client_error_retries": 0}), flush=True)
    if a.dry_run:
        return
    mp.write_text(canonical(manifest), encoding="utf-8")
    factor_db = open_cache(a.cache)
    decision_db = open_cache(decision_cache)
    try:
        # Constructing the Agent and client performs no network call.
        client = client_for(cfg)
        agent = FNDAgent(decision_db, factor_db, client, cfg, factors, capabilities)
        rows = run_samples(samples, agent, out, resume=not a.no_resume,
                           retry_errors=a.retry_errors, fsync=not a.no_fsync)
        if a.label_map:
            metrics = offline_metrics(samples, rows, a.label_field, json.loads(a.label_map))
            (out / "metrics.json").write_text(canonical(metrics), encoding="utf-8")
            print(canonical(metrics), flush=True)
    finally:
        decision_db.close()
        factor_db.close()


if __name__ == "__main__":
    main()
