import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .base import open_cache
from .factor_cache import (analyze, read_reason, import_reasons, select_failed_samples,
                           select_baseline_samples, load_factors)
from .factor_groups import load_group_config, sample_group_combo, make_group_plan
from .pilot import (sample_combo, make_plan, paired, aggregate, decision_spec,
                    decision_operation, ANCHORED_REVISION, REVISION, JUDGE as FACTOR_JUDGE)
from .explore import classify, combinations, explore_sample
from .run_base import load_traces, import_traces, run_sample
from .base import REASON, JUDGE, DIRECT, canonical

class MockClient:
    def __init__(self):
        self.calls=0
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def create(self,**kwargs):
        self.calls+=1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content='{"reasoning":"Observed context."}'))],usage=None)

class Tests(unittest.TestCase):
    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            db=open_cache(Path(d)/"cache.sqlite")
            cfg=dict(dataset="FakeSV",model="m",model_revision="1",base_url="mock",
                     max_tokens=100,seed=42)
            client=MockClient()
            s={"video_id":"1"}
            f={"factor_id":"a","definition":"test","question":"test?"}
            self.assertFalse(analyze(db,client,cfg,s,f,lambda:"input")["cache_hit"])
            cfg.update(model="new",max_tokens=200)
            def fail():
                raise AssertionError("Cache hit should not load media")
            self.assertTrue(analyze(db,client,cfg,s,f,fail)["cache_hit"])
            self.assertEqual(read_reason(db,"FakeSV","1","a"),"Observed context.")
            cfg["overwrite_cache"]=["factor/a"]
            self.assertFalse(analyze(db,client,cfg,s,f,lambda:"new")["cache_hit"])
            self.assertEqual(client.calls,2)
            db.close()
    def test_import(self):
        with tempfile.TemporaryDirectory() as d:
            db=open_cache(Path(d)/"cache.sqlite")
            p=Path(d)/"r.jsonl"
            p.write_text(json.dumps({"video_id":"1","factor_id":"a","reasoning":"cached"})+"\n")
            self.assertEqual(import_reasons(db,p,"FakeSV",{"a":{}},{"1"}),1)
            self.assertEqual(import_reasons(db,p,"FakeSV",{"a":{}},{"1"}),0)
            self.assertEqual(read_reason(db,"FakeSV","1","a"),"cached")
            db.close()
    def test_select_failed_samples(self):
        def row(sid, pred, label="fake"):
            return {"video_id":sid,"label":label,
                    "judge":{"output":{"prediction":pred}},
                    "reasoning":{"output":{"observations":[],"interpretation":[],"limitations":[]}},
                    "direct":{"output":{"prediction":"fake"}}}
        samples=[{"video_id":str(i),"label":"fake"} for i in range(1,7)]
        rows=[row("1","real"),row("2","fake"),row("3","invalid"),
              row("4","real","real"),row("6","real"),row("6","real")]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"traces.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows)+"\n")
            selected,stats=select_failed_samples(samples,path,"label",{"fake":"fake"},"FakeSV")
            self.assertEqual([r["video_id"] for r in selected],["1"])
            self.assertEqual(stats["base_correct"],1)
            self.assertEqual(stats["base_wrong"],1)
            self.assertEqual(stats["skipped"],4)

    def test_direct_representative_panel_and_failures(self):
        samples=[{"video_id":str(i),"label":y} for i,y in
                 enumerate(("fake","fake","real"),start=1)]
        rows=[
            {"video_id":"1","label":"fake","direct":{"output":{"prediction":"fake","reason":"x"}}},
            {"video_id":"2","label":"fake","direct":{"output":{"prediction":"real","reason":"x"}}},
            {"video_id":"3","label":"real","direct":{"output":{"prediction":"fake","reason":"x"}}},
        ]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"traces.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows)+"\n")
            mapping={"fake":"fake","real":"real"}
            panel,stats=select_baseline_samples(
                samples,path,"label",mapping,"FakeSV","direct","all")
            self.assertEqual([r["video_id"] for r in panel],["1","2","3"])
            self.assertEqual((stats["base_correct"],stats["base_wrong"]),(1,2))
            failed,stats=select_baseline_samples(
                samples,path,"label",mapping,"FakeSV","direct","failed")
            self.assertEqual([r["video_id"] for r in failed],["2","3"])
            self.assertEqual(stats["selected"],2)

    def test_anchored_revision_request(self):
        cfg={"text_only":True,"fields":["title"]}
        sample={"video_id":"1","title":"x"}
        payload={"factor_analyses":[],
                 "previous_prediction":{"prediction":"real","reason":"base"}}
        instruction,items=decision_spec("anchored",sample,cfg,payload)
        self.assertEqual(instruction,ANCHORED_REVISION)
        content=items()
        self.assertEqual(json.loads(content[0]["text"]),{"title":"x"})
        self.assertEqual(json.loads(content[1]["text"]),payload)
        revision_instruction,revision_items=decision_spec("revision",sample,cfg,payload)
        self.assertEqual(revision_instruction,REVISION)
        self.assertEqual(json.loads(revision_items),payload)
        reasoning_instruction,_=decision_spec("reasoning",sample,cfg,payload)
        self.assertEqual(reasoning_instruction,FACTOR_JUDGE)
        self.assertIn("/anchored/v1/",decision_operation("anchored",["a"]))
        self.assertNotEqual(decision_operation("anchored",["a"]),
                            decision_operation("revision",["a"]))
        with self.assertRaises(ValueError):
            decision_spec("unknown",sample,cfg,payload)

    def test_factor_groups_and_plans(self):
        factors=load_factors(Path(__file__).with_name("high_importance_factors.csv"))
        config=load_group_config(Path(__file__).with_name("factor_groups.json"),factors)
        groups=config["groups"]
        self.assertEqual(len(factors),65)
        self.assertEqual(sum(map(len,groups.values())),65)
        combo=sample_group_combo(factors,groups,7,0.5,random.Random(42))
        self.assertEqual(len(combo),7)
        self.assertEqual(sum(fid in combo for members in groups.values() for fid in members),7)
        membership={fid:name for name,members in groups.items() for fid in members}
        self.assertEqual(len({membership[fid] for fid in combo}),7)
        again=sample_group_combo(factors,groups,7,0.5,random.Random(42))
        self.assertEqual(combo,again)
        plan=make_group_plan(factors,groups,[3,7,10],2,42,0.5,
                             ("balanced","only","ablation"))
        self.assertEqual(len(plan),20)
        self.assertEqual(sum(x["strategy"]=="group_only" for x in plan),7)
        self.assertEqual(sum(x["strategy"]=="group_ablation" for x in plan),7)
        for item in plan:
            if item["strategy"]=="group_ablation":
                self.assertEqual(len(item["factors"]),65-len(groups[item["group"]]))
                self.assertFalse(set(item["factors"])&set(groups[item["group"]]))
        broken={"version":"v1","groups":{"x":["claim_plausibility_001"]}}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"groups.json"
            path.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                load_group_config(path,factors)

    def test_group_cost_aggregation(self):
        labels=["fake","real"]
        baseline=[{"output":{"prediction":"real"},"cache_hit":False},
                  {"output":{"prediction":"real"},"cache_hit":False}]
        child=[{"output":{"prediction":"fake"},"cache_hit":False,
                "usage":{"prompt_tokens":100,"completion_tokens":20}},
               {"output":{"prediction":"fake"},"cache_hit":False,
                "usage":{"prompt_tokens":100,"completion_tokens":20}}]
        stats=paired(labels,baseline,child)
        record={"run":"x","mode":"anchored","strategy":"group_only","group":"source",
                "k":1,"alpha":None,"operation_id":"op",**stats}
        summary=aggregate(labels,baseline,[record],{"x":child})
        self.assertEqual(summary[0]["group"],"source")
        self.assertEqual(summary[0]["total_repairs"],1)
        self.assertEqual(summary[0]["total_regressions"],1)
        self.assertEqual(summary[0]["net_repairs"],0)
        self.assertEqual(summary[0]["prompt_tokens"],200)
        self.assertEqual(summary[0]["completion_tokens"],40)

    def test_sampling(self):
        factors={str(i):{"importance":i} for i in range(10)}
        a=sample_combo(factors,5,0.5,random.Random(42))
        self.assertEqual(len(set(a)),5)
        self.assertEqual(a,sample_combo(factors,5,0.5,random.Random(42)))
        self.assertEqual(len(make_plan(factors,[3,10],[0,1],2,42)),6)
    def test_paired(self):
        def r(p):
            return {"output":{"prediction":p},"cache_hit":False}
        result=paired(["real","fake"],[r("fake"),r("fake")],[r("real"),r("real")])
        self.assertEqual((result["repairs"],result["regressions"],result["gain"]),(1,1,0))

class ExplorationTests(unittest.TestCase):
    def test_partition_and_plan(self):
        row={"label":"fake","judge":{"output":{"prediction":"real"}}}
        self.assertEqual(classify(row,[]),"unresolved")
        self.assertEqual(classify(row,[{"judge":{"output":{"prediction":"fake"}}}]),"factor_repaired")
        row["judge"]["output"]["prediction"]="fake"
        self.assertEqual(classify(row,[]),"base_correct")
        factors={str(i):{"importance":i} for i in range(8)}
        plan=combinations(factors,[2,3],0.5,10,42)
        self.assertEqual(len(plan),10)
        self.assertEqual(len({tuple(x) for x in plan}),10)
        self.assertEqual(plan,combinations(factors,[2,3],0.5,10,42))

    def test_base_and_exploration(self):
        class Client:
            def __init__(self):
                self.prompts=[]
                self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
            def create(self,**kwargs):
                system=kwargs["messages"][0]["content"]
                self.prompts.append(system)
                if system==REASON:
                    obj={"observations":["x"],"interpretation":[],"limitations":[]}
                elif system==JUDGE:
                    obj={"prediction":"real","reason":"base"}
                elif system==DIRECT:
                    text=str(kwargs["messages"][1]["content"])
                    obj={"prediction":"fake" if "factor_analyses" in text else "real","reason":"decision"}
                else:
                    self.assert_factor(system)
                    obj={"reasoning":"factor evidence"}
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(obj)))],usage=None)
            def assert_factor(self,system):
                assert system.startswith("You are a short-video content analyst. Answer ONLY the given question.")
                assert "Factor definition:" not in system
        with tempfile.TemporaryDirectory() as d:
            db=open_cache(Path(d)/"cache.sqlite")
            client=Client()
            cfg=dict(dataset="FakeSV",model="m",model_revision="1",base_url="mock",
                     max_tokens=100,seed=42,fields=["title"],text_only=True,max_frames=1)
            sample={"video_id":"1","title":"x"}
            row=run_sample(db,client,cfg,sample)
            row["label"]="fake"
            self.assertEqual(client.prompts,[REASON,JUDGE,DIRECT])
            path=Path(d)/"traces.jsonl"
            path.write_text(canonical(row)+"\n")
            rows=load_traces(path,{"1":"fake"},"FakeSV")
            import_traces(db,rows,"FakeSV")
            factors={"a":{"factor_id":"a","definition":"d","question":"q?","importance":1}}
            result=explore_sample(db,client,cfg,sample,row,factors,[["a"]])
            self.assertEqual(result["category"],"factor_repaired")
            self.assertEqual(client.prompts[-1],DIRECT)
            self.assertEqual(len(client.prompts),5)
            again=explore_sample(db,client,cfg,sample,row,factors,[["a"]])
            self.assertEqual(result["category"],"factor_repaired")
            self.assertEqual(len(client.prompts),5)
            row["label"]="real"
            self.assertEqual(explore_sample(db,client,cfg,sample,row,factors,[["a"]])["category"],"base_correct")
            self.assertEqual(len(client.prompts),5)
            db.close()

if __name__=="__main__":
    unittest.main()
