"""Verify the single-Agent implementation without real models or data."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_REGISTRY = "cca898741f3066ab1572330b968b84c1f742db0192de3567ad824367cb0be5c9"


def main():
    checks = []

    def require(name, condition, detail=None):
        checks.append({"check": name, "passed": bool(condition), "detail": detail})

    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, text=True,
                            capture_output=True)
    require("feature branch", branch.returncode == 0 and
            branch.stdout.strip() == "feature/single-agent-anchored-revision", branch.stdout.strip())
    required = ["rsi_fnd/agent.py", "rsi_fnd/agent_schema.py", "rsi_fnd/agent_capabilities.py",
                "rsi_fnd/agent_runner.py", "rsi_fnd/factor_capabilities.json", "AGENT.md"]
    require("implementation files", all((ROOT / p).is_file() for p in required))

    sys.path.insert(0, str(ROOT))
    from rsi_fnd.agent_capabilities import DIRECT_GROUPS, load_capabilities
    from rsi_fnd.factor_cache import load_factors
    factors = load_factors(ROOT / "rsi_fnd/high_importance_factors.csv")
    registry = hashlib.sha256((ROOT / "rsi_fnd/high_importance_factors.csv").read_bytes()).hexdigest()
    require("frozen registry hash", registry == EXPECTED_REGISTRY and len(factors) == 65)
    try:
        caps = load_capabilities(ROOT / "rsi_fnd/factor_capabilities.json", factors, registry)
        valid_caps = len(caps.entries) == 65
        proxy_safe = all(not (c["can_direct_real"] or c["can_direct_fake"])
                         for c in caps.entries.values() if c["group"] not in DIRECT_GROUPS)
    except Exception as exc:
        valid_caps, proxy_safe = False, False
        checks.append({"check": "capability load error", "passed": False, "detail": str(exc)})
    require("65 explicit capabilities", valid_caps)
    require("proxy families cannot initiate revision", proxy_safe)

    agent = (ROOT / "rsi_fnd/agent.py").read_text(encoding="utf-8")
    runner = (ROOT / "rsi_fnd/agent_runner.py").read_text(encoding="utf-8")
    base = (ROOT / "rsi_fnd/base.py").read_text(encoding="utf-8")
    schema = (ROOT / "rsi_fnd/agent_schema.py").read_text(encoding="utf-8")
    require("robust multi-candidate parser", all(term in base for term in
            ("json_objects", "parse_with_validator", "```(?:json|JSON)?", "raw_decode")))
    require("format-only retry, cached validation and strict provenance", all(term in base for term in
            ("invoke_checked", "max_format_retries", "provenance_mismatch",
             "Cached output failed current validation")) and
            "client_max_retries" in (ROOT / "rsi_fnd/factor_cache.py").read_text())
    require("single Agent and complete identity", agent.count("class FNDAgent") == 1 and
            all(term in agent for term in ("all_tool_events", "final_early_stop",
                                           "final_forced_full", "verified_revision")))
    require("factor schema and control-field isolation", all(term in schema for term in
            ("parse_factor", "registry hash mismatch", "parse_review", "Deliberately allowlist")))
    require("per-sample durable append and fingerprinted resume", all(term in runner for term in
            ('open("a"', "f.flush()", "os.fsync", "retry_errors", "except Exception",
             "sample_fingerprint", "Input changed")))
    require("separate caches and label-free runtime", "Decision cache must differ" in runner and
            "make_runtime_view" in agent and "LABEL_FIELDS" in agent)

    env = dict(__import__("os").environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run([sys.executable, "-m", "unittest", "rsi_fnd.test_base", "rsi_fnd.test_agent"],
                          cwd=ROOT, text=True, capture_output=True, env=env)
    match = __import__("re").search(r"Ran (\d+) tests", proc.stderr)
    tests = int(match.group(1)) if match else 0
    require("23 mock regression tests", proc.returncode == 0 and tests == 23,
            {"tests": tests, "stderr_tail": proc.stderr[-1000:]})
    diff = subprocess.run(["git", "diff", "--check"], cwd=ROOT, text=True, capture_output=True)
    require("no whitespace errors", diff.returncode == 0, diff.stdout[-500:])
    result = {"version": "v1", "checks_total": len(checks),
              "checks_passed": sum(c["passed"] for c in checks), "checks": checks,
              "real_model_calls": 0, "real_data_samples": 0, "accuracy_claimed": False}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if all(c["passed"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
