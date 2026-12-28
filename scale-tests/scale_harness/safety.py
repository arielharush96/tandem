"""Explicit target binding and read-only checks for the Forge foundation and model pools."""

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import urlsplit
from .config import MODELS, TP, REPLICAS, require


def name(value: str) -> str:
    require(
        isinstance(value, str)
        and re.fullmatch(r"[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?", value),
        f"invalid resource name {value!r}",
    )
    return value


def validate(site: dict, tier: str, harnesses: tuple[str, ...], maximum: int) -> None:
    target = site["target"]
    require(
        Path(target["kubeconfig"]).is_absolute() and target["context"].strip(),
        "explicit kubeconfig and context required",
    )
    for url in (target["expected_api_server"], site["thanos"]):
        parts = urlsplit(url)
        require(
            parts.scheme == "https"
            and parts.hostname
            and not parts.username
            and not parts.path
            and not parts.query
            and not parts.fragment,
            "expected https://hostname[:port]",
        )
    ns = name(site["namespace"])
    require(
        ns.startswith("aharush-")
        and name(site["runtime_secret"]).startswith("aharush-"),
        "dedicated aharush namespace and runtime secret required",
    )
    nodes = site["agents"] + site["gpus"]
    require(
        len(set(map(name, nodes))) == 6
        and len(site["agents"]) == len(site["gpus"]) == 3,
        "three distinct agent and three GPU workers required",
    )
    require(maximum <= site["max_agents"], "scale exceeds site limit")
    require(0 < site["max_skew_seconds"] <= 60, "invalid maximum launch skew")
    for section in ("requests", "limits"):
        values = site["resources"][section]
        require(
            set(values) == {"cpu", "memory"}
            and all(isinstance(v, str) and v for v in values.values()),
            "set CPU and memory requests and limits",
        )
    for h in harnesses:
        require(
            re.fullmatch(r"[a-zA-Z0-9._:/-]+@sha256:[0-9a-f]{64}", site["images"][h]),
            f"pin live {h} image by digest",
        )
    require(set(site["pools"]) == set(REPLICAS[tier]), "unexpected topology pools")
    pods: list[str] = []
    for pool, count in REPLICAS[tier].items():
        p = site["pools"][pool]
        name(p["namespace"])
        name(p["service"])
        require(
            not ("router_prefix" in p and "router_pods" in p),
            "choose one router selector",
        )
        if "router_pods" in p:
            require(
                isinstance(p["router_pods"], list)
                and p["router_pods"]
                and all(name(k) for k in p["router_pods"]),
                "empty router inventory",
            )
        require(len(p["pods"]) == count, f"{pool} requires {count} pods")
        pods.extend(map(name, p["pods"]))
        require(
            type(p["port"]) is int and 0 < p["port"] <= 65535, "invalid inference port"
        )
    require(len(set(pods)) == len(pods), "duplicate model pods")
    require(
        site["review_sha256"] and re.fullmatch("[a-f0-9]{64}", site["review_sha256"]),
        "pin Forge review hash",
    )


def verify_report(site: dict, report: dict) -> None:
    target = site["target"]
    require(
        report["status"] == "READY_BACKEND_SANDBOX"
        and report["review_sha256"] == site["review_sha256"],
        "Forge installation is incomplete or differs from reviewed plan",
    )
    require(
        report["target"]["context"] == target["context"]
        and report["target"]["api_server"] == target["expected_api_server"],
        "Forge target mismatch",
    )
    ready = report["readiness"]
    backend = ready["backend_sandbox"]
    require(
        ready["run_namespace"] == backend["namespace"] == site["namespace"]
        and backend["ready"] is True
        and backend["workspace_mount_write_read_remove"] == "passed",
        "Forge workspace not verified",
    )


class Cluster:
    def __init__(self, site: dict):
        self.site = site
        self.ns = site["namespace"]
        target = site["target"]
        self.base = [
            "oc",
            "--kubeconfig",
            target["kubeconfig"],
            "--context",
            target["context"],
        ]
        actual = self.command(
            self.ns,
            "config",
            "view",
            "--minify",
            "-o",
            "jsonpath={.clusters[0].cluster.server}",
        )
        require(actual == target["expected_api_server"], "unexpected API server")
        self.base.extend(["--server", actual])

    def command(
        self, ns: str, *args: str, body: dict | None = None, timeout: int = 60
    ) -> str:
        result = subprocess.run(
            [*self.base, "--namespace", name(ns), *args],
            input=json.dumps(body) if body is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode:
            raise RuntimeError(f"oc {args[0]} failed: {result.stderr[:400]}")
        return result.stdout.strip()

    def get(self, ns: str, kind: str, key: str) -> dict:
        return json.loads(self.command(ns, "get", kind, name(key), "-o", "json"))

    def preflight(self, tier: str, report: dict, maximum: int) -> None:
        site = self.site
        verify_report(site, report)
        labels = self.get(self.ns, "namespace", self.ns)["metadata"]["labels"]
        require(
            labels.get("forge.openshift.io/installation") == report["installation_id"]
            and report["installation_id"],
            "Forge namespace ownership mismatch",
        )
        require(
            self.command(self.ns, "whoami") == report["target"]["identity"],
            "Forge identity mismatch",
        )
        self.command(self.ns, "get", "secret", site["runtime_secret"], "-o", "name")
        self.command(
            self.ns, "get", "configmap", "openshift-service-ca.crt", "-o", "name"
        )
        ready = report["readiness"]
        for key, kind in (("gateway", "statefulset"), ("controller", "deployment")):
            item = ready[key]
            require(
                self.get(item["namespace"], kind, item[kind])["status"].get(
                    "readyReplicas", 0
                )
                > 0,
                f"{key} not ready",
            )
        for node in site["agents"] + site["gpus"]:
            obj = self.get(self.ns, "node", node)
            status = obj["status"]
            require(
                not obj["spec"].get("unschedulable")
                and any(
                    c["type"] == "Ready" and c["status"] == "True"
                    for c in status["conditions"]
                ),
                f"{node} unavailable",
            )
            gpu = node in site["gpus"]
            require(
                int(status["allocatable"].get("nvidia.com/gpu", 0))
                == (8 if gpu else 0),
                f"{node} GPU layout",
            )
            if not gpu:
                require(
                    int(status["allocatable"]["pods"]) >= 2 * ((maximum + 2) // 3),
                    f"{node} pod limit too low even before platform overhead",
                )
        used: dict[str, int] = {}
        for pool in REPLICAS[tier]:
            p = site["pools"][pool]
            endpoints = self.get(p["namespace"], "endpoints", p["service"])
            targets = {
                addr["targetRef"]["name"]
                for s in endpoints.get("subsets", [])
                for addr in s.get("addresses", [])
            }
            require(targets, f"{pool} has no ready endpoints")
            if "router_prefix" in p:
                prefix = p["router_prefix"]
                require(
                    isinstance(prefix, str)
                    and prefix.strip()
                    and bool(targets)
                    and all(t.startswith(prefix) for t in targets),
                    f"{pool} router service does not select ready pods with prefix {prefix!r}",
                )
            elif "router_pods" in p:
                require(
                    targets == set(p["router_pods"]),
                    f"{pool} router service does not select expected router replicas",
                )
            else:
                require(
                    targets == set(p["pods"]),
                    f"{pool} service does not select expected replicas",
                )
            service = self.get(p["namespace"], "service", p["service"])
            require(
                any(x["port"] == p["port"] for x in service["spec"]["ports"]),
                f"{pool} port mismatch",
            )
            for pod in p["pods"]:
                obj = self.get(p["namespace"], "pod", pod)
                spec = obj["spec"]
                node = spec["nodeName"]
                require(
                    node in site["gpus"][: 2 if tier == "t3" else 3]
                    and any(
                        c["type"] == "Ready" and c["status"] == "True"
                        for c in obj["status"]["conditions"]
                    ),
                    f"{pod} placement or readiness",
                )
                containers = [
                    c
                    for c in spec["containers"]
                    if c.get("resources", {}).get("limits", {}).get("nvidia.com/gpu")
                ]
                require(
                    len(containers) == 1
                    and int(containers[0]["resources"]["limits"]["nvidia.com/gpu"])
                    == TP[pool],
                    f"{pod} GPU count",
                )
                args = " ".join(
                    containers[0].get("command", []) + containers[0].get("args", [])
                )
                tp = re.search(r"(?:--tensor-parallel-size|-tp)[ =](\d+)", args)
                require(
                    MODELS[pool] in args
                    and (int(tp[1]) if tp else 1) == TP[pool]
                    and re.search(r"--max-model-len[ =]262144\b", args),
                    f"{pod} model, TP or context length mismatch",
                )
                used[node] = used.get(node, 0) + TP[pool]
        require(
            len(used) == (2 if tier == "t3" else 3) and set(used.values()) == {8},
            "unexpected GPU packing",
        )
