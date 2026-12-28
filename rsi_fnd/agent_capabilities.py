"""Versioned, explicit FACTOR capabilities; direct revision is default-deny."""
from dataclasses import dataclass
import json
from pathlib import Path

from .base import digest

DIRECT_GROUPS = frozenset(("claim", "alignment", "temporal_spatial"))
BOOL_FIELDS = ("can_direct_real", "can_direct_fake", "can_rebut", "can_change_context",
               "affects_final", "proxy_only", "default_eligible")


@dataclass(frozen=True)
class CapabilitySet:
    version: str
    registry_hash: str
    config_hash: str
    entries: dict

    @property
    def eligible(self):
        return frozenset(fid for fid, cap in self.entries.items()
                         if can_affect_final(cap) and cap["default_eligible"])


def can_direct(cap, polarity):
    if cap["group"] not in DIRECT_GROUPS:
        return False
    return cap["can_direct_real"] if polarity == "real" else cap["can_direct_fake"]


def can_affect_final(cap):
    return (cap["affects_final"] or cap["can_direct_real"] or cap["can_direct_fake"] or
            cap["can_rebut"] or cap["can_change_context"])


def load_capabilities(path, factors, registry_hash):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = config.get("capabilities")
    if not isinstance(config.get("version"), str) or not isinstance(rows, list):
        raise ValueError("Capability config needs a version and capability list")
    if config.get("registry_hash") != registry_hash:
        raise ValueError("Capability registry hash mismatch")
    entries = {}
    for cap in rows:
        fid = cap.get("factor_id")
        if fid in entries or fid not in factors:
            raise ValueError("Duplicate or unknown factor capability: " + str(fid))
        if any(type(cap.get(k)) is not bool for k in BOOL_FIELDS):
            raise ValueError("Capability booleans must be explicit: " + fid)
        if cap["group"] not in DIRECT_GROUPS and (cap["can_direct_real"] or cap["can_direct_fake"]):
            raise ValueError("Proxy family cannot initiate revision: " + fid)
        expected = digest({"factor_id": fid, "name": factors[fid]["name"],
                           "definition": factors[fid]["definition"],
                           "question": factors[fid]["question"]})
        if cap.get("semantic_hash") != expected:
            raise ValueError("Factor semantic hash mismatch: " + fid)
        entries[fid] = dict(cap)
    if set(entries) != set(factors):
        raise ValueError("Capabilities must exactly cover the factor registry")
    return CapabilitySet(config["version"], registry_hash, digest(config), entries)
