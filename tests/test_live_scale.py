"""Offline tests only. Block process creation in every controller test."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1] / "scale-tests"
sys.path.insert(0, str(ROOT))
import render  # noqa: E402
from scale_harness import config, safety, runner, fleet, worker, collect  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("unexpected process")
    )
    monkeypatch.setattr(
        collect, "fetch", lambda *a, **k: pytest.fail("unexpected network")
    )


def site(tier="t3"):
    s = json.loads((ROOT / "site.example.json").read_text())
    s["images"] = {
        h: "registry.invalid/" + h + "@sha256:" + "a" * 64 for h in config.HARNESSES
    }
    s["pools"] = json.loads((ROOT / "deploy" / f"{tier}.pools.json").read_text())
    s["review_sha256"] = "a" * 64
    return s


@pytest.mark.parametrize("tier", ["t1", "t2", "t3"])
def test_plans_and_render(tier, tmp_path):
    s = site(tier)
    safety.validate(s, tier, config.HARNESSES, 544)
    assert runner.main(tier, ["--results-root", str(tmp_path)]) == 0
    data = json.loads(next(tmp_path.rglob("plan.json")).read_text())
    assert data["fleet_count"] == 180
    assert len(data["cohorts"]["544"]) == 544
    assert Counter(j["family"] for j in data["cohorts"]["64"]) == dict(
        swe=21, research=16, pa=14, cs=13
    )
    docs, pools = render.render(
        tier, "aharush-inference", s["namespace"], [], render.IMAGE, 0
    )
    assert pools == s["pools"]
    assert docs == list(
        yaml.safe_load_all((ROOT / "deploy" / f"{tier}.yaml").read_text())
    )
    gpus = Counter()
    for doc in docs:
        assert doc["metadata"]["name"].startswith("aharush-")
        if doc["kind"] != "StatefulSet":
            continue
        spec = doc["spec"]
        pod = spec["template"]["spec"]
        pool = doc["metadata"]["labels"]["aharush-pool"]
        c = pod["containers"][0]
        assert config.MODELS[pool] in c["args"]
        assert c["args"][c["args"].index("--tensor-parallel-size") + 1] == str(
            config.TP[pool]
        )
        gpus[pod["nodeSelector"]["aharush-gpu-slot"]] += spec["replicas"] * int(
            c["resources"]["limits"]["nvidia.com/gpu"]
        )
    assert sorted(gpus.values()) == [8] * (2 if tier == "t3" else 3)


def test_invalid_inputs(tmp_path):
    assert runner.main("t1", ["--sizes", "64", "4"]) == 1
    with pytest.raises(SystemExit):
        runner.main("t1", ["--execute"])
    bad = json.loads(config.DEFAULT_TASKS.read_text())
    bad["cs"] = ["one", "one"]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    assert runner.main("t1", ["--tasks", str(p)]) == 1
    s = site()
    s["agents"][1] = s["gpus"][0]
    with pytest.raises(ValueError, match="distinct"):
        safety.validate(s, "t3", config.HARNESSES, 4)
    with pytest.raises(ValueError, match="Forge"):
        safety.verify_report(s, {"status": "NOT_READY"})


def test_target(monkeypatch):
    calls = []

    def fake(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "https://wrong", "")

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ValueError, match="API server"):
        safety.Cluster(site())
    assert len(calls) == 1 and all(
        f in calls[0] for f in ("--context", "--kubeconfig", "--namespace")
    )


def tiny(h="openclaw"):
    return next(config.plan("t3", (h,), (4,), 1, config.DEFAULT_TASKS))


def grade(job):
    return {
        "passed": job["family"] != "cs",
        "telemetry": {
            "model": job["model"],
            "endpoint": job["endpoint"],
            "requests": 10,
            "turns": 8,
            "llm_seconds": 5,
            "queue_seconds": 2,
            "tool_seconds": 1,
            "host_seconds": 2,
            "prefix_queries": 1,
            "prefix_hits": 0,
            "compactions": 0,
        },
    }


class Fake:
    def __init__(self):
        self.site = site()
        self.ns = self.site["namespace"]
        self.items = {}
        self.start = None
        self.failure = False

    def get(self, ns, kind, key):
        return self.items[kind + "/" + key]

    def command(self, ns, *args, body=None, **kw):
        assert ns == self.ns
        if args[0] == "create":
            key = body["kind"].lower() + "/" + body["metadata"]["name"]
            assert key not in self.items
            body["metadata"]["uid"] = "uid-" + key
            self.items[key] = deepcopy(body)
            return json.dumps(body)
        if args[0] == "replace":
            self.start = float(body["data"]["start"])
            return ""
        if args[0] == "get":
            items = []
            for key in args[2:-2]:
                item = deepcopy(self.get(ns, "pod", key))
                item["spec"]["nodeName"] = item["spec"]["nodeSelector"][
                    "kubernetes.io/hostname"
                ]
                item["status"] = {
                    "phase": "Failed"
                    if self.failure
                    else ("Succeeded" if self.start else "Running"),
                    "conditions": [{"type": "Ready", "status": "True"}],
                }
                items.append(item)
            return json.dumps({"items": items})
        if args[0] == "logs":
            if self.failure:
                return ""
            job = json.loads(
                self.get(ns, "pod", args[1])["spec"]["containers"][0]["env"][0]["value"]
            )
            return "AHARUSH_RESULT " + json.dumps(
                {
                    **job,
                    **grade(job),
                    "requests_log": [
                        {
                            "status": 200,
                            "begin": self.start + 1,
                            "first_byte": self.start + 2,
                            "end": self.start + 3,
                        }
                    ]
                    * 10,
                    "begin": self.start + 0.1,
                    "end": self.start + 10,
                }
            )
        assert args[0] == "delete"
        del self.items[args[1]]
        return ""


@pytest.mark.parametrize("h", config.HARNESSES)
def test_fake_fleet(h, monkeypatch, tmp_path):
    cluster = Fake()
    monkeypatch.setattr(fleet, "collect", lambda *args: None)
    stats = fleet.execute(cluster, tiny(h), tmp_path)
    assert stats["peak"] == 4 and stats["pass_at_1"] == 0.75
    assert not cluster.items
    jobs = json.loads((tmp_path / "assignments.json").read_text())
    assert {j["family"]: j["pool"] for j in jobs} == dict(
        swe="large", research="large", cs="small", pa="small"
    )
    assert all(j["pool"] in j["endpoint"] for j in jobs)


@pytest.mark.parametrize("fail_pod", [True, False])
def test_failed_fleet_preserves_failure(fail_pod, monkeypatch, tmp_path):
    cluster = Fake()
    cluster.failure = fail_pod

    def broken(*args):
        raise ValueError("no metrics")

    monkeypatch.setattr(fleet, "collect", broken)
    with pytest.raises(ValueError, match="no metrics"):
        fleet.execute(cluster, tiny(), tmp_path)
    assert not cluster.items
    assert ("unexpected Failed" in (tmp_path / "failures.json").read_text()) == fail_pod


def test_refuse_replaced_resource(tmp_path):
    c = Fake()
    inv = fleet.Inventory(c, "aharush-test", tmp_path)
    inv.create(fleet.configmap(c.ns, inv.run, inv.run, {}))
    c.get(c.ns, "configmap", inv.run)["metadata"]["uid"] = "different"
    with pytest.raises(ValueError, match="ownership changed"):
        inv.cleanup()
    assert c.items


def test_worker_cleanup(monkeypatch, tmp_path):
    events = []
    job = fleet.assignments(tiny(), site(), "aharush-test")[0]

    def phase(action, j, **kwargs):
        events.append(action)
        return {**j, "fresh": True, "prompt": "test", "clean": True}

    monkeypatch.setattr(worker, "lifecycle", phase)
    monkeypatch.setattr(worker, "READY", tmp_path / "ready")
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    (tmp_path / "start").write_text("1")
    with pytest.raises(RuntimeError, match="barrier"):
        worker.session(job, [])
    assert events == ["prepare", "close"]


def test_partial_statistics():
    samples = [
        dict(
            status="ok",
            harness="hermes",
            n=n,
            peak=n,
            duration=100,
            launch_skew=1,
            pass_at_1=1,
            requests_per_second=r,
        )
        for n, r in ((4, 3), (4, 5), (64, 3))
    ]
    assert collect.aggregate(samples)["hermes-4"]["requests_per_second"]["mean"] == 4
    assert collect.boundaries(samples)[0]["upper"] == 64


@pytest.mark.parametrize("tier", ["t1", "t2", "t3"])
def test_cluster_preflight_from_yaml(tier, monkeypatch):
    s = site(tier)
    obj = object.__new__(safety.Cluster)
    obj.site = s
    obj.ns = s["namespace"]
    report = {
        "target": {
            "identity": "test",
            "context": s["target"]["context"],
            "api_server": s["target"]["expected_api_server"],
        },
        "installation_id": "test",
        "review_sha256": s["review_sha256"],
        "status": "READY_BACKEND_SANDBOX",
        "readiness": {
            "gateway": {"namespace": "gw", "statefulset": "gw"},
            "controller": {"namespace": "ctrl", "deployment": "ctrl"},
            "run_namespace": obj.ns,
            "backend_sandbox": {
                "namespace": obj.ns,
                "ready": True,
                "workspace_mount_write_read_remove": "passed",
            },
        },
    }
    docs, _ = render.render(
        tier, "aharush-inference", obj.ns, s["gpus"], render.IMAGE, 0
    )
    ready = [{"type": "Ready", "status": "True"}]

    def get(ns, kind, key):
        if kind == "namespace":
            return {"metadata": {"labels": {"forge.openshift.io/installation": "test"}}}
        if kind == "node":
            return {
                "spec": {},
                "status": {
                    "conditions": ready,
                    "allocatable": {
                        "nvidia.com/gpu": "8" if key in s["gpus"] else "0",
                        "pods": "400",
                    },
                },
            }
        if kind == "pod":
            spec = next(
                doc["spec"]["template"]["spec"]
                for doc in docs
                if doc["kind"] == "StatefulSet"
                and doc["metadata"]["name"] == key.rsplit("-", 1)[0]
            )
            return {
                "spec": {
                    **spec,
                    "nodeName": spec["nodeSelector"]["kubernetes.io/hostname"],
                },
                "status": {"conditions": ready},
            }
        if kind == "endpoints":
            p = next(p for p in s["pools"].values() if p["service"] == key)
            return {
                "subsets": [
                    {"addresses": [{"targetRef": {"name": k}} for k in p["pods"]]}
                ]
            }
        if kind == "service":
            return next(
                d
                for d in docs
                if d["kind"] == "Service" and d["metadata"]["name"] == key
            )
        return {"status": {"readyReplicas": 1}}

    monkeypatch.setattr(obj, "get", get)
    monkeypatch.setattr(obj, "command", lambda *a: "test")
    obj.preflight(tier, report, 544)
    with pytest.raises(ValueError, match="pod limit"):
        obj.preflight(tier, report, 610)


@pytest.mark.parametrize("h", config.HARNESSES)
def test_worker_measures_requests(h, monkeypatch, tmp_path):
    job = fleet.assignments(tiny(h), site(), "aharush-test")[0]
    calls = []
    events = []

    def phase(action, j, **kwargs):
        calls.append(action)
        if action == "prepare":
            assert kwargs["provider_url"].endswith("/v1")
            return {**j, "fresh": True, "prompt": "test"}
        if action == "grade":
            return grade(job)
        return {"clean": True}

    def drive(j, prompt):
        events.append({"begin": 11, "end": 12, "first_byte": 11.1, "status": 200})
        return {"result": "done"}

    monkeypatch.setattr(worker, "lifecycle", phase)
    monkeypatch.setattr(worker, "drive", drive)
    monkeypatch.setattr(worker, "READY", tmp_path / "ready")
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker.signal, "alarm", lambda t: None)
    monkeypatch.setattr(worker.time, "sleep", lambda t: None)
    clock = iter((9, 10, 13))
    monkeypatch.setattr(worker.time, "time", lambda: next(clock))
    (tmp_path / "start").write_text("10")
    result = worker.session(job, events)
    assert calls == ["prepare", "grade", "close"]
    assert result["telemetry"]["requests"] == 1


def test_model_transport(monkeypatch):
    from scale_harness import inference
    import io
    import ssl

    job = fleet.assignments(tiny(), site(), "aharush-test")[0]
    events = []
    sent = []

    class Backend:
        def __init__(self, host, port, **kw):
            assert host == "aharush-t3-large.aharush-inference.svc" and port == 8000

        def request(self, method, path, body, headers):
            sent.append(json.loads(body))

        def getresponse(self):
            self.status = 200
            self.read1 = io.BytesIO(b"answer").read1
            return self

        def getheader(self, k, default):
            return default

        def close(self):
            pass

    monkeypatch.setattr(inference.http.client, "HTTPSConnection", Backend)
    cls = inference.transport(job, events, ssl.create_default_context())
    handler = object.__new__(cls)
    handler.path = "/v1/chat/completions"
    handler.command = "POST"
    handler.wfile = io.BytesIO()
    handler.request_version = "HTTP/1.1"
    handler.requestline = "POST /v1/chat/completions HTTP/1.1"
    for model in (job["model"], "incorrect"):
        data = json.dumps({"model": model, "temperature": 0.8}).encode()
        handler.rfile = io.BytesIO(data)
        handler.headers = {"Content-Length": str(len(data))}
        handler.do_POST()
    assert sent == [{"model": job["model"], "temperature": 0}]
    assert len(events) == 1 and events[0]["status"] == 200
    assert b"400" in handler.wfile.getvalue()


def test_oom_and_failed_agent(tmp_path):
    c = Fake()
    jobs = fleet.assignments(tiny(), site(), "aharush-test")
    inv = fleet.Inventory(c, "aharush-test", tmp_path)
    rows = fleet.results(inv, jobs[:1], {jobs[0]["workspace"]: "OOMKilled"}, 10, 100)
    job = jobs[1]
    stats = grade(job)["telemetry"]
    stats.update(turns=0, requests=1)
    rows.append(
        {
            **job,
            "passed": False,
            "begin": 11,
            "end": 13,
            "telemetry": stats,
            "agent_error": "timeout",
            "requests_log": [{"status": 503, "begin": 11, "end": 12}],
        }
    )
    summary = collect.summarize(rows, 10)
    assert summary["failed_agents"] == 2 and summary["oom_killed"] == 1
    assert (
        summary["http_errors"] == 1
        and summary["peak"] == 1
        and summary["duration"] == 2
    )
    assert summary["pass_at_1"] == 0


def test_oom_query_and_missing_metrics(monkeypatch, tmp_path):
    q = collect.queries(site(), "t3", "aharush-test")["oom"]
    assert q.count("aharush-test-.*") == 2 and "max by" in q

    def fetch(s, query, *args):
        if query == q:
            raise RuntimeError("unavailable")
        return {}

    monkeypatch.setattr(collect, "fetch", fetch)
    with pytest.raises(ValueError, match="missing metrics: oom"):
        collect.collect(site(), "t3", "aharush-test", tmp_path, 0, 1)


def test_router_probe(monkeypatch):
    import io

    s = site()
    for p in s["pools"].values():
        p["router_prefix"] = "router-"
    jobs = fleet.assignments(tiny(), s, "aharush-test")
    assert sum(job["probe_router"] for job in jobs) == 2

    class Wrong:
        def open(self, *a, **kw):
            return io.BytesIO(b'{"model":"wrong","choices":[{}]}')

    monkeypatch.setattr(worker.urllib.request, "build_opener", lambda *a: Wrong())
    with pytest.raises(RuntimeError, match="router"):
        worker.probe_router(jobs[0]["model"])


@pytest.mark.parametrize("infra", [True, False])
def test_resume_and_exit_status(monkeypatch, tmp_path, infra):
    c = Fake()
    monkeypatch.setenv("THANOS_TOKEN", "test")
    monkeypatch.setattr(runner, "verify_report", lambda *a: None)
    monkeypatch.setattr(runner, "preflight_metrics", lambda *a: None)
    monkeypatch.setattr(runner, "Cluster", lambda s: c)
    monkeypatch.setattr(c, "preflight", lambda *a: None, raising=False)
    path = tmp_path / "site.json"
    path.write_text(json.dumps(site()))
    report = tmp_path / "report.json"
    report.write_text("{}")
    args = [
        "--execute",
        "--site",
        str(path),
        "--forge-report",
        str(report),
        "--results-root",
        str(tmp_path),
        "--sizes",
        "4",
        "--harness",
        "hermes",
        "--repetitions",
        "2",
    ]
    calls = []

    def execute(c, f, out):
        calls.append(f.repetition)
        bad = len(calls) == 1
        if bad and infra:
            raise ValueError("cleanup incomplete")
        return dict(
            peak=4,
            failed_agents=int(bad),
            http_errors=0,
            skew_exceeded=False,
            requests_per_second=1,
            duration=10,
            pass_at_1=0,
            launch_skew=0,
        )

    monkeypatch.setattr(runner, "execute", execute)
    assert runner.main("t3", args) == 1
    assert calls == ([1] if infra else [1, 2])
    out = next(tmp_path.rglob("plan.json")).parent
    args.extend(["--resume", str(out)])
    assert runner.main("t3", args + ["--repetitions", "3"]) == 1
    assert runner.main("t3", args) == 0
    assert calls == ([1, 1, 2] if infra else [1, 2, 1])
    assert json.loads((out / "complete.json").read_text()) == {
        "fleets": 2,
        "ok": 2,
        "failed": 0,
    }
    assert not c.items
