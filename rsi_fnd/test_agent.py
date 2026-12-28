import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .agent import FNDAgent, DIRECT_AGENT, FINAL, POLICY, REVIEW, make_runtime_view
from .agent_capabilities import CapabilitySet, load_capabilities
from .agent_runner import TraceStore, error_row, offline_metrics, run_samples, sample_manifest
from .agent_schema import parse_action, parse_direct, parse_factor, parse_final, parse_review
from .base import canonical, digest, open_cache, parse
from .factor_cache import parse_reason


class ScriptedClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        self.requests.append(kwargs)
        if not self.responses:
            raise AssertionError("Unexpected extra model call")
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        if callable(value):
            value = value(kwargs)
        usage = None
        if isinstance(value, tuple):
            value, usage_dict = value
            usage = SimpleNamespace(model_dump=lambda: usage_dict)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=value))],
                               usage=usage)


def direct(pred="real", **kwargs):
    return {"prediction": pred, "reason": "direct reason", "core_claims": [{"claim_id": "c1", "text": "claim"}],
            "content_basis": ["observed"], "decision_relevant_gaps": ["visual evidence"],
            "needs_review": True, "proxy_only_reason": False, **kwargs}


def query(fid="a"):
    return {"action": "query_factor", "factor_id": fid,
            "focus": {"claim_id": "c1", "why_now": "decision gap",
                      "could_change_decision_if": "direct contradiction"}}


def factor(fid="a", relation="contradicts", status="answered", unit="u1", registry="test-reg", claim="c1"):
    return {"factor_id": fid, "registry_hash": registry, "status": status,
            "answer": "no" if status == "answered" else "unclear",
            "observation": "specific contradiction" if status == "answered" else "",
            "claim_relation": {"claim_id": claim,
                               "relation": relation if status == "answered" else "unresolved"},
            "media_refs": ["text:01"] if status == "answered" else [],
            "unit_id": unit, "limitations": "mock"}


def final(action="keep", unit="u1", basis="direct_contradiction"):
    result = {"action": action, "reason": "final reason", "counterevidence": "none"}
    if action == "revise":
        result.update(direct_error="missed contradiction", evidence_unit_id=unit,
                      revision_basis=basis)
    return result


def review(kwargs):
    payload = json.loads(kwargs["messages"][1]["content"][-1]["text"])
    return canonical({"supported": True, "evidence_hash": payload["evidence_hash"],
                      "media_hash": payload["media_hash"], "media_refs": ["text:01"],
                      "reason": "raw input supports the revision"})


def capability(fid, group="alignment", direct_ok=True, affects=True):
    return {"factor_id": fid, "semantic_hash": "semantic-" + fid, "group": group,
            "can_direct_real": direct_ok, "can_direct_fake": direct_ok,
            "can_rebut": affects, "can_change_context": False, "affects_final": affects,
            "proxy_only": group in {"source", "framing", "editing", "visual"},
            "default_eligible": affects, "redundancy_key": fid, "valid_modalities": ["text"], "scope": "mock"}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.decision = open_cache(root / "decision.sqlite")
        self.factors_db = open_cache(root / "factors.sqlite")
        self.cfg = {"dataset": "Mock", "model": "m", "model_revision": "1", "base_url": "mock",
                    "max_tokens": 256, "seed": 42, "fields": ["title"], "text_only": True,
                    "max_frames": 1, "max_format_retries": 1, "max_total_inference_calls": 12}
        self.sample = {"video_id": "1", "title": "claim", "label": "fake", "frames": []}

    def tearDown(self):
        self.decision.close()
        self.factors_db.close()
        self.tmp.cleanup()

    def make_agent(self, client, caps=None, **updates):
        caps = caps or {"a": capability("a")}
        factors = {fid: {"factor_id": fid, "name": fid, "definition": "definition",
                         "question": "question", "importance": 1} for fid in caps}
        capset = CapabilitySet("test-v1", "test-reg", digest(caps), caps)
        cfg = {**self.cfg, **updates}
        return FNDAgent(self.decision, self.factors_db, client, cfg, factors, capset)

    def test_01_robust_parsers_and_strict_semantics(self):
        obj = direct()
        self.assertEqual(parse(canonical(obj), True)["prediction"], "real")
        fenced = "Here is the result.\n```json\n" + canonical({"final_prediction": "fake", "rationale": "x"}) + "\n```\nDone"
        self.assertEqual(parse(fenced, True)["prediction"], "fake")
        self.assertEqual(parse([{"type": "text", "text": canonical(obj)}], True)["prediction"], "real")
        self.assertEqual(parse_reason("```json\n{\"analysis\":\"observed\"}\n```")["reasoning"], "observed")
        parsed = parse_direct("prefix " + canonical({**obj, "core_claims": ["claim"]}) + " suffix")
        self.assertEqual(parsed["core_claims"][0]["claim_id"], "c1")
        hostile = factor()
        hostile.update(prediction="fake", skip_recheck=True)
        normalized = parse_factor(canonical(hostile), factor_id="a", registry_hash="test-reg",
                                  valid_claims={"c1"}, valid_media_refs={"text:01"})
        self.assertNotIn("prediction", normalized)
        self.assertNotIn("skip_recheck", normalized)
        with self.assertRaises(ValueError):
            parse_factor(canonical({**factor(), "media_refs": ["frame:99"]}), factor_id="a",
                         registry_hash="test-reg", valid_claims={"c1"}, valid_media_refs={"text:01"})
        with self.assertRaises(ValueError):
            parse_factor(canonical({**factor(), "registry_hash": "wrong"}), factor_id="a",
                         registry_hash="test-reg", valid_claims={"c1"}, valid_media_refs={"text:01"})
        with self.assertRaises(ValueError):
            parse_review(canonical({"supported": "false", "evidence_hash": "e", "media_hash": "m",
                                    "media_refs": ["text:01"]}), evidence_hash="e", media_hash="m",
                         valid_media_refs={"text:01"})
        self.assertEqual(parse_action(canonical({"action": "STOP"}), {"a"})["action"], "keep")
        self.assertEqual(parse_final(canonical(final("revise")))["action"], "revise")

    def test_02_verified_bidirectional_revision_and_cache_replay(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
        responses = [(canonical(direct()), usage), (canonical(query()), usage),
                     (canonical(factor()), usage), (canonical(final("revise")), usage), review]
        client = ScriptedClient(responses)
        row = self.make_agent(client).run_sample(self.sample)
        self.assertEqual((row["baseline_prediction"], row["final_prediction"], row["stop_reason"]),
                         ("real", "fake", "verified_revision"))
        self.assertTrue(row["revision_eligible"])
        self.assertEqual(row["budget_usage"]["actual_model_calls"], 5)
        replay = self.make_agent(ScriptedClient([])).run_sample(self.sample)
        self.assertEqual(replay["final_prediction"], "fake")
        self.assertEqual(replay["budget_usage"]["actual_model_calls"], 0)
        self.assertEqual(replay["budget_usage"]["cache_hits"], 5)
        self.assertEqual(row["budget_usage"]["usage"], {"prompt_tokens": 40, "completion_tokens": 8})
        self.assertEqual(replay["budget_usage"]["usage"], {})
        changed = self.make_agent(ScriptedClient([]), model="other")
        with self.assertRaises(ValueError):
            changed.run_sample(self.sample)

    def test_03_source_unknown_conflict_and_mode_identity_fail_closed(self):
        source = {"s": capability("s", group="source", direct_ok=False)}
        client = ScriptedClient([canonical(direct()), canonical(query("s")), canonical(factor("s")),
                                 canonical(final("revise"))])
        row = self.make_agent(client, source).run_sample(self.sample)
        self.assertEqual((row["final_prediction"], row["stop_reason"]), ("real", "revision_not_eligible"))
        unknown_client = ScriptedClient([canonical(direct()), canonical(query()),
                                         canonical(factor(status="insufficient_evidence")), canonical(final())])
        unknown = self.make_agent(unknown_client).run_sample(self.sample)
        self.assertEqual((unknown["final_prediction"], unknown["bounds_closed"]), ("real", False))
        no_caps = {"a": capability("a", affects=False)}
        no_caps["a"].update(can_rebut=False, can_direct_real=False, can_direct_fake=False)
        early = self.make_agent(ScriptedClient([canonical(direct()), canonical(final())]), no_caps).run_sample(self.sample)
        full = self.make_agent(ScriptedClient([canonical(direct()), canonical(final())]), no_caps,
                               early_stop=False).run_sample(self.sample)
        self.assertNotEqual(early["operation_id"], full["operation_id"])
        self.assertNotEqual(early["trace_id"], full["trace_id"])

    def test_04_invalid_output_retries_but_api_error_does_not(self):
        client = ScriptedClient(["not-json", "prefix\n```json\n" + canonical(direct()) + "\n```",
                                 canonical({"action": "keep"}), canonical(final())])
        row = self.make_agent(client).run_sample(self.sample)
        self.assertEqual(client.calls, 4)
        self.assertEqual(row["budget_usage"]["format_retries"], 1)
        replay = self.make_agent(ScriptedClient([])).run_sample(self.sample)
        self.assertEqual((replay["final_prediction"], replay["budget_usage"]["actual_model_calls"]),
                         ("real", 0))
        failed = ScriptedClient([RuntimeError("API down")])
        with self.assertRaisesRegex(RuntimeError, "API down"):
            self.make_agent(failed).run_sample({**self.sample, "video_id": "api-error"})
        self.assertEqual(failed.calls, 1)
        invalid = self.make_agent(ScriptedClient(["bad", "still-bad"])).run_sample(
            {**self.sample, "video_id": "invalid-direct"})
        self.assertEqual((invalid["status"], invalid["final_prediction"],
                          invalid["budget_usage"]["actual_model_calls"]), ("unresolved", None, 2))

    def test_05_factor_error_is_not_retried_and_budget_blocks_review(self):
        responses = [canonical(direct()), canonical(query()), RuntimeError("factor unavailable"),
                     canonical({"action": "keep"}), canonical(final())]
        client = ScriptedClient(responses)
        row = self.make_agent(client).run_sample(self.sample)
        self.assertEqual(client.calls, 5)
        self.assertEqual(row["events"][0]["normalized_status"], "tool_error")
        self.assertEqual(row["final_prediction"], "real")
        limited = ScriptedClient([canonical(direct()), canonical(query()), canonical(factor()),
                                  canonical(final("revise"))])
        held = self.make_agent(limited, max_total_inference_calls=4).run_sample(self.sample)
        self.assertEqual((held["final_prediction"], held["stop_reason"]), ("real", "recheck_failed"))
        self.assertEqual(limited.calls, 4)

    def test_06_per_sample_persistence_resume_and_offline_labels(self):
        class Good:
            def run_sample(self, sample):
                return {**error_row(sample, RuntimeError("placeholder")), "status": "ok",
                        "baseline_prediction": "real", "final_prediction": "real", "prediction": "real",
                        "stop_reason": "owner_kept", "degraded_status": False}
        class Mixed:
            def run_sample(self, sample):
                if sample["video_id"] == "2":
                    raise RuntimeError("bad sample")
                return Good().run_sample(sample)
        Good.cfg = self.cfg
        Mixed.cfg = self.cfg
        samples = [{"video_id": str(i), "label": "real"} for i in (1, 2, 3)]
        rows = run_samples(samples, Mixed(), self.tmp.name, fsync=True)
        self.assertEqual([rows[str(i)]["status"] for i in (1, 2, 3)], ["ok", "error", "ok"])
        lines = (Path(self.tmp.name) / "traces.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertNotIn("label", lines[0])
        run_samples(samples, Mixed(), self.tmp.name)
        self.assertEqual(len((Path(self.tmp.name) / "traces.jsonl").read_text().splitlines()), 3)
        rows = run_samples(samples, Good(), self.tmp.name, retry_errors=True)
        self.assertEqual(rows["2"]["status"], "ok")
        metrics = offline_metrics(samples, rows, "label", {"real": "real"})
        self.assertEqual(metrics["agent"]["accuracy"], 1)

    def test_08_same_unit_conflict_invalidates_revision(self):
        caps = {"a": capability("a"), "c": capability("c", group="claim")}
        responses = [canonical(direct()), canonical(query("a")), canonical(factor("a", unit="shared")),
                     canonical(query("c")),
                     canonical(factor("c", relation="corroborates", unit="shared")),
                     canonical(final("revise", unit="shared"))]
        row = self.make_agent(ScriptedClient(responses), caps).run_sample(self.sample)
        self.assertEqual(row["conflicts"], ["shared"])
        self.assertEqual((row["final_prediction"], row["stop_reason"]),
                         ("real", "revision_not_eligible"))

    def test_09_cached_factor_is_bound_to_current_core_claims(self):
        two_claims = direct()
        two_claims["core_claims"].append({"claim_id": "c2", "text": "second claim"})
        first = self.make_agent(ScriptedClient([
            canonical(two_claims), canonical(query()), canonical(factor(claim="c2")),
            canonical(final())]))
        first.factors["a"]["definition"] = "definition"
        # First run admits evidence on c2 and keeps; its structured FACTOR result is now cached.
        first_direct = two_claims
        first_row = first.run_sample(self.sample)
        self.assertEqual(first_row["final_prediction"], "real")
        second_db = open_cache(Path(self.tmp.name) / "second-decision.sqlite")
        try:
            second_client = ScriptedClient([
                canonical(direct()), canonical(query()), canonical(factor()), canonical(final())])
            second = FNDAgent(second_db, self.factors_db, second_client, self.cfg,
                              first.factors, first.capabilities)
            second_row = second.run_sample(self.sample)
            self.assertEqual(second_row["final_prediction"], "real")
            self.assertEqual(second_client.calls, 4)
            self.assertEqual(second_row["budget_usage"]["cache_hits"], 0)
        finally:
            second_db.close()

    def test_10_input_identity_and_malformed_sample_resume(self):
        caps = {"a": capability("a", affects=False)}
        caps["a"].update(can_rebut=False, can_direct_real=False, can_direct_fake=False)
        client = ScriptedClient([canonical(direct()), canonical(final()),
                                 canonical(direct()), canonical(final())])
        agent = self.make_agent(client, caps)
        one = agent.run_sample(self.sample)
        two = agent.run_sample({**self.sample, "video_id": "2", "title": "different"})
        self.assertEqual(len({one["operation_id"], two["operation_id"]}), 2)
        self.assertEqual(len({one["trace_id"], two["trace_id"]}), 2)

        class Good:
            cfg = self.cfg
            def run_sample(self, sample):
                return {**error_row(sample, RuntimeError("placeholder")), "status": "ok",
                        "final_prediction": "real", "degraded_status": False}
        malformed = [{"video_id": "1", "title": "a", "label": "real"},
                     {"title": "missing", "label": "real"},
                     {"video_id": "3", "title": "c", "label": "real"}]
        ids, fingerprints = sample_manifest(malformed, self.cfg)
        self.assertEqual(ids, ["1", "missing-id-2", "3"])
        self.assertIsNone(fingerprints["missing-id-2"])
        rows = run_samples(malformed, Good(), Path(self.tmp.name) / "malformed")
        self.assertEqual([rows[s]["status"] for s in ("1", "missing-id-2", "3")],
                         ["ok", "error", "ok"])
        malformed_metrics = offline_metrics(malformed, rows, "label", {"real": "real"})
        self.assertEqual((malformed_metrics["n"], malformed_metrics["agent"]["invalid"]), (3, 1))
        changed = [{"video_id": "1", "title": "changed"}]
        changed_rows = run_samples(changed, Good(), Path(self.tmp.name) / "malformed")
        self.assertEqual(changed_rows["1"]["status"], "error")
        self.assertIn("Input changed", changed_rows["1"]["error"]["message"])

    def test_11_real_default_core_revision_is_budget_reachable(self):
        root = Path(__file__).parent
        from .factor_cache import load_factors
        factors = load_factors(root / "high_importance_factors.csv")
        registry = hashlib.sha256((root / "high_importance_factors.csv").read_bytes()).hexdigest()
        caps = load_capabilities(root / "factor_capabilities.json", factors, registry)
        eligible = sorted(caps.eligible)
        self.assertEqual(len(eligible), 6)
        responses = [canonical(direct())]
        for fid in eligible:
            responses.extend((canonical(query(fid)), canonical(factor(fid, registry=registry))))
        responses.extend((canonical(final("revise")), review))
        client = ScriptedClient(responses)
        agent = FNDAgent(self.decision, self.factors_db, client,
                         {**self.cfg, "max_total_inference_calls": 16}, factors, caps)
        row = agent.run_sample(self.sample)
        self.assertEqual((row["final_prediction"], row["stop_reason"]),
                         ("fake", "verified_revision"))
        self.assertEqual(row["budget_usage"]["factor_attempts"], 6)
        self.assertEqual(row["budget_usage"]["actual_model_calls"], 15)

    def test_12_failure_cost_and_degraded_metrics_are_honest(self):
        client = ScriptedClient([RuntimeError("API down")])
        agent = self.make_agent(client)
        rows = run_samples([self.sample], agent, Path(self.tmp.name) / "failure")
        self.assertEqual(client.calls, 1)
        self.assertEqual(rows["1"]["budget_usage"]["actual_model_calls"], 1)
        final_failure = self.make_agent(ScriptedClient([
            canonical(direct()), canonical({"action": "keep"}), RuntimeError("final unavailable")]))
        row = final_failure.run_sample({**self.sample, "video_id": "final-error"})
        self.assertTrue(row["degraded_status"])
        metrics = offline_metrics([{**self.sample, "video_id": "final-error"}],
                                  {"final-error": row}, "label", {"fake": "fake"})
        self.assertEqual(metrics["agent"]["accuracy"], 0)
        self.assertEqual(metrics["agent"]["invalid"], 1)
        self.assertEqual(metrics["paired_to_direct"]["actual_calls"], 3)

    def test_07_real_registry_capabilities_cover_65(self):
        root = Path(__file__).parent
        from .factor_cache import load_factors
        factors = load_factors(root / "high_importance_factors.csv")
        registry = hashlib.sha256((root / "high_importance_factors.csv").read_bytes()).hexdigest()
        caps = load_capabilities(root / "factor_capabilities.json", factors, registry)
        self.assertEqual(len(caps.entries), 65)
        self.assertTrue(all(not (c["can_direct_real"] or c["can_direct_fake"])
                            for c in caps.entries.values()
                            if c["group"] in {"source", "framing", "editing", "visual"}))
        view = make_runtime_view(self.sample, ["title"])
        self.assertNotIn("label", view)
        with self.assertRaises(ValueError):
            make_runtime_view(self.sample, ["label"])


if __name__ == "__main__":
    unittest.main()
