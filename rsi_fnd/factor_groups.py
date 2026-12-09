"""Validated factor families and deterministic group-level pilot plans."""
import json
import math
import random
from pathlib import Path

EXPERIMENTS = frozenset(("balanced", "only", "ablation"))

def load_group_config(path, factors):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    version = config.get("version")
    groups = config.get("groups")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Factor-group config needs a nonempty version")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Factor-group config needs nonempty groups")
    normalized = {}
    assigned = []
    for name, members in groups.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(members, list) or not members:
            raise ValueError("Each factor group needs a name and nonempty member list")
        if name in normalized:
            raise ValueError("Duplicate factor group: " + name)
        if any(not isinstance(fid, str) or not fid for fid in members):
            raise ValueError("Invalid factor ID in group: " + name)
        normalized[name] = sorted(members)
        assigned.extend(members)
    duplicates = sorted({fid for fid in assigned if assigned.count(fid) > 1})
    unknown = sorted(set(assigned) - set(factors))
    missing = sorted(set(factors) - set(assigned))
    if duplicates or unknown or missing:
        raise ValueError("Factor groups must exactly cover factors; " +
                         json.dumps({"duplicates": duplicates, "unknown": unknown,
                                     "missing": missing}, ensure_ascii=False))
    return {"version": version, "groups": normalized}

def draw_one(factors, pool, alpha, rng):
    scale = max(max(factors[fid]["importance"] for fid in pool), 1e-12)
    weights = [(factors[fid]["importance"] / scale + 1e-6) ** alpha for fid in pool]
    return rng.choices(pool, weights=weights, k=1)[0]

def sample_group_combo(factors, groups, k, alpha, rng):
    """Sample without replacement, rotating through randomized family orders."""
    if not 1 <= k <= len(factors) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid grouped sampling parameters")
    remaining = {name: sorted(members) for name, members in groups.items()}
    selected = []
    while len(selected) < k:
        order = sorted(remaining)
        rng.shuffle(order)
        progressed = False
        for name in order:
            pool = remaining[name]
            if not pool:
                continue
            fid = draw_one(factors, pool, alpha, rng)
            selected.append(fid)
            pool.remove(fid)
            progressed = True
            if len(selected) == k:
                break
        if not progressed:
            raise ValueError("Unable to complete grouped factor combination")
    return sorted(selected)

def make_group_plan(factors, groups, sizes, repeats, seed, alpha, experiments):
    experiments = frozenset(experiments)
    if not experiments or experiments - EXPERIMENTS:
        raise ValueError("Unknown or empty group experiment set")
    if repeats < 1 or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid group plan budget")
    for k in sizes:
        if not 1 <= k <= len(factors):
            raise ValueError("Combination size out of range")
    rng = random.Random(seed)
    plan = []
    if "balanced" in experiments:
        for k in sorted(set(sizes)):
            if k == len(factors):
                continue
            for replicate in range(repeats):
                plan.append({"strategy": "grouped", "k": k, "alpha": alpha,
                             "replicate": replicate,
                             "factors": sample_group_combo(
                                 factors, groups, k, alpha, rng)})
    all_factors = sorted(factors)
    for name in sorted(groups):
        members = sorted(groups[name])
        if "only" in experiments:
            plan.append({"strategy": "group_only", "group": name, "k": len(members),
                         "alpha": None, "replicate": 0, "factors": members})
        if "ablation" in experiments:
            retained = [fid for fid in all_factors if fid not in set(members)]
            plan.append({"strategy": "group_ablation", "group": name,
                         "k": len(retained), "alpha": None, "replicate": 0,
                         "factors": retained})
    return plan
