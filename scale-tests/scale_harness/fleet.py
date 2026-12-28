"""One isolated fleet. Never adopt resources and never restart shared services."""

from dataclasses import asdict
import json
from pathlib import Path
import time
import uuid
from .collect import collect, summarize
from .config import Fleet, MODELS, require
from .safety import Cluster


def assignments(fleet: Fleet, site: dict, run: str) -> list[dict]:
    jobs: list[dict] = []
    for index, assignment in enumerate(fleet.assignments):
        pool = site["pools"][assignment.pool]
        probe = ("router_prefix" in pool or "router_pods" in pool) and not any(
            j["pool"] == assignment.pool for j in jobs
        )
        jobs.append(
            {
                **asdict(assignment),
                "probe_router": probe,
                "harness": fleet.harness,
                "workspace": f"{run}-{index:04}",
                "node": site["agents"][index % 3],
                "temperature": 0.0,
                "subagents": False,
                "model": MODELS[assignment.pool],
                "endpoint": f"https://{pool['service']}.{pool['namespace']}.svc:{pool['port']}",
            }
        )
    return jobs


def pod(site: dict, run: str, job: dict) -> dict:
    container = {
        "name": "agent",
        "image": site["images"][job["harness"]],
        "command": ["python3", "-B", "/etc/aharush/worker.py"],
        "env": [{"name": "ASSIGNMENT", "value": json.dumps(job)}],
        "envFrom": [{"secretRef": {"name": site["runtime_secret"]}}],
        "workingDir": "/tmp",
        "securityContext": {
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
        },
        "resources": site["resources"],
        "readinessProbe": {
            "exec": {"command": ["test", "-f", "/tmp/aharush-ready"]},
            "periodSeconds": 10,
        },
        "volumeMounts": [
            {"name": "gate", "mountPath": "/etc/aharush", "readOnly": True},
            {"name": "ca", "mountPath": "/etc/aharush-ca", "readOnly": True},
        ],
    }
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": job["workspace"],
            "namespace": site["namespace"],
            "labels": {"aharush-run": run},
        },
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "enableServiceLinks": False,
            "activeDeadlineSeconds": 93600,
            "terminationGracePeriodSeconds": 120,
            "nodeSelector": {"kubernetes.io/hostname": job["node"]},
            "securityContext": {
                "runAsNonRoot": True,
                "seccompProfile": {"type": "RuntimeDefault"},
            },
            "containers": [container],
            "volumes": [
                {"name": "gate", "configMap": {"name": run}},
                {"name": "ca", "configMap": {"name": "openshift-service-ca.crt"}},
            ],
        },
    }


def configmap(ns: str, run: str, key: str, data: dict) -> dict:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"namespace": ns, "name": key, "labels": {"aharush-run": run}},
        "data": data,
    }


class Inventory:
    def __init__(self, cluster: Cluster, run: str, out: Path):
        self.cluster = cluster
        self.run = run
        self.owned: dict[str, str] = {}
        self.out = out

    def create(self, obj: dict) -> dict:
        key = obj["kind"].lower() + "/" + obj["metadata"]["name"]
        require(
            obj["metadata"]["name"].startswith("aharush-")
            and obj["metadata"]["namespace"] == self.cluster.ns
            and obj["metadata"]["labels"]["aharush-run"] == self.run,
            "invalid ownership",
        )
        with (self.out / "inventory.jsonl").open("a") as log:
            print(json.dumps({"attempt": key, "run": self.run}), file=log, flush=True)
            created = json.loads(
                self.cluster.command(
                    self.cluster.ns, "create", "-f", "-", "-o", "json", body=obj
                )
            )
            uid = created["metadata"]["uid"]
            self.owned[key] = uid
            print(json.dumps({"created": key, "uid": uid}), file=log)
        return created

    def verify(self, obj: dict) -> None:
        meta = obj["metadata"]
        key = obj["kind"].lower() + "/" + meta["name"]
        require(
            meta["namespace"] == self.cluster.ns
            and meta["labels"]["aharush-run"] == self.run
            and meta["uid"] == self.owned[key],
            f"ownership changed: {key}",
        )

    def cleanup(self) -> None:
        errors = []
        for key in reversed(self.owned):
            try:
                obj = self.cluster.get(self.cluster.ns, *key.split("/"))
                self.verify(obj)
                self.cluster.command(
                    self.cluster.ns,
                    "delete",
                    key,
                    "--wait=true",
                    "--timeout=180s",
                    timeout=195,
                )
            except Exception as exc:
                errors.append(f"{key}: {exc}")
        require(not errors, "cleanup incomplete: " + str(errors))


def _termination_reason(obj: dict) -> str:
    status = obj.get("status", {})
    if status.get("reason") in ("Evicted", "DeadlineExceeded"):
        return str(status["reason"])
    for cs in status.get("containerStatuses", []):
        if cs.get("name", "agent") != "agent":
            continue
        term = cs.get("state", {}).get("terminated") or cs.get("lastState", {}).get(
            "terminated"
        )
        if term and term.get("reason"):
            return str(term["reason"])
    return str(status.get("reason") or status.get("phase") or "Unknown")


def wait_for(
    inv: Inventory, jobs: list[dict], deadline: float, finished: bool
) -> dict[str, str]:
    pending = {j["workspace"]: j["node"] for j in jobs}
    terminal_reasons: dict[str, str] = {}
    while pending:
        require(time.time() < deadline, f"fleet timeout: {len(pending)} outstanding")
        names = list(pending)
        for offset in range(0, len(names), 40):
            batch = names[offset : offset + 40]
            data = json.loads(
                inv.cluster.command(inv.cluster.ns, "get", "pod", *batch, "-o", "json")
            )
            for obj in data.get("items", [data]):
                inv.verify(obj)
                key = obj["metadata"]["name"]
                status = obj["status"]
                phase = status.get("phase")
                if not finished:
                    require(
                        phase not in ("Failed", "Succeeded"),
                        f"{key} unexpected {phase} before barrier: {_termination_reason(obj)}",
                    )
                    if any(
                        c["type"] == "Ready" and c["status"] == "True"
                        for c in status.get("conditions", [])
                    ):
                        require(
                            obj["spec"]["nodeName"] == pending[key],
                            f"{key} node mismatch",
                        )
                        del pending[key]
                elif phase in ("Succeeded", "Failed"):
                    require(
                        obj["spec"]["nodeName"] == pending[key], f"{key} node mismatch"
                    )
                    terminal_reasons[key] = (
                        "Succeeded"
                        if phase == "Succeeded"
                        else _termination_reason(obj)
                    )
                    del pending[key]
        if pending:
            time.sleep(10)
    return terminal_reasons


def results(
    inv: Inventory,
    jobs: list[dict],
    reasons: dict[str, str],
    start: float,
    ended: float,
) -> list[dict]:
    rows = []
    for job in jobs:
        key = job["workspace"]
        reason = reasons.get(key, "Unknown")
        lost = reason in ("OOMKilled", "Evicted", "DeadlineExceeded")
        log = (
            ""
            if lost
            else inv.cluster.command(
                inv.cluster.ns, "logs", key, "-c", "agent", "--tail=1500"
            )
        )
        lines = [
            line for line in log.splitlines() if line.startswith("AHARUSH_RESULT ")
        ]
        if len(lines) == 1:
            row = json.loads(lines[0].split(" ", 1)[1])
            require(all(row[k] == v for k, v in job.items()), "incorrect assignment")
            require(reason == "Succeeded", f"{key} unexpected termination: {reason}")
            row["pod_reason"] = reason
        else:
            require(
                lost,
                f"{key} {reason}: expected exactly one result and verified cleanup",
            )
            row = {
                **job,
                "begin": start,
                "end": ended,
                "passed": False,
                "pod_reason": reason,
                "telemetry": None,
                "requests_log": [],
            }
        rows.append(row)
        (inv.out / (key + ".json")).write_text(json.dumps(row))
    return rows


def execute(cluster: Cluster, fleet: Fleet, out: Path) -> dict:
    run = "aharush-" + uuid.uuid4().hex[:16]
    inv = Inventory(cluster, run, out)
    jobs = assignments(fleet, cluster.site, run)
    (out / "assignments.json").write_text(json.dumps(jobs, indent=2))
    errors = []
    started = time.time()
    start = 0.0
    stats: dict = {}
    created = []
    reasons: dict[str, str] = {}
    try:
        gate = inv.create(
            configmap(
                cluster.ns,
                run,
                run,
                {
                    key: Path(__file__).with_name(key).read_text()
                    for key in ("worker.py", "inference.py")
                },
            )
        )
        for job in jobs:
            inv.create(pod(cluster.site, run, job))
            created.append(job)
        wait_for(inv, jobs, started + 3600, False)
        start = time.time() + 180
        gate["data"]["start"] = str(start)
        inv.verify(gate)
        cluster.command(cluster.ns, "replace", "-f", "-", body=gate)
        reasons = wait_for(inv, jobs, start + 88400, True)
    except Exception as exc:
        errors.append(str(exc))
    finally:
        ended = time.time()
        try:
            (out / "timing.json").write_text(
                json.dumps(
                    {"created": started, "barrier": start, "end": ended, "run": run}
                )
            )
        except OSError as exc:
            errors.append(str(exc))
        try:
            if created:
                rows = results(inv, created, reasons, start, ended)
                if not errors:
                    stats = summarize(rows, start)
                    stats["skew_exceeded"] = (
                        stats["launch_skew"] > cluster.site["max_skew_seconds"]
                    )
                    (out / "fleet.json").write_text(json.dumps(stats))
                    stats.pop("live")
                    stats.pop("arrivals_per_second")
        except Exception as exc:
            errors.append(str(exc))
        finally:
            try:
                inv.cleanup()
            except Exception as exc:
                errors.append(str(exc))
        try:
            if created:
                collect(cluster.site, fleet.tier, run, out, started, ended)
        except Exception as exc:
            errors.append(str(exc))
        (out / "failures.json").write_text(json.dumps(errors))
    require(not errors, "; ".join(errors))
    return stats
