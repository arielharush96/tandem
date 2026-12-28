"""Render independent OpenShift vLLM baselines without invoking the cluster CLI."""

import argparse
import json
from pathlib import Path
import yaml  # type: ignore[import-untyped]

from scale_harness.config import MODELS, TP, REPLICAS, require
from scale_harness.safety import name

IMAGE = "registry.redhat.io/rhaiis/vllm-cuda-rhel9:3.5.0"
LAYOUT = {
    "t1": {"large": (2, 2, 2)},
    "t2": {"small": (8, 8, 8)},
    "t3": {"large": (2, 1, 0), "small": (0, 4, 0)},
}


def server(pool: str, service: str, selector: dict, image: str, offload: int) -> dict:
    tp = TP[pool]
    args = [
        "serve",
        "/models/" + pool,
        "--served-model-name",
        MODELS[pool],
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        str(tp),
        "--max-model-len",
        "262144",
        "--language-model-only",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--ssl-certfile",
        "/tls/tls.crt",
        "--ssl-keyfile",
        "/tls/tls.key",
    ]
    if offload:
        args.extend(
            ["--kv-offloading-backend", "native", "--kv-offloading-size", str(offload)]
        )
    req = {
        "cpu": str(8 * tp),
        "memory": f"{64 * tp + offload}Gi",
        "nvidia.com/gpu": str(tp),
    }
    limits = {"memory": f"{128 * tp + offload}Gi", "nvidia.com/gpu": str(tp)}
    probe = {
        "httpGet": {"path": "/health", "port": "https", "scheme": "HTTPS"},
        "timeoutSeconds": 5,
        "periodSeconds": 10,
    }
    return {
        "automountServiceAccountToken": False,
        "nodeSelector": selector,
        "terminationGracePeriodSeconds": 120,
        "securityContext": {
            "runAsNonRoot": True,
            "seccompProfile": {"type": "RuntimeDefault"},
        },
        "containers": [
            {
                "name": "vllm",
                "image": image,
                "command": ["vllm"],
                "args": args,
                "resources": {"requests": req, "limits": limits},
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                },
                "ports": [{"name": "https", "containerPort": 8000}],
                "env": [
                    {"name": "HOME", "value": "/tmp"},
                    {"name": "HF_HUB_OFFLINE", "value": "1"},
                    {"name": "VLLM_NO_USAGE_STATS", "value": "1"},
                ],
                "startupProbe": {**probe, "failureThreshold": 180},
                "readinessProbe": {**probe, "failureThreshold": 3},
                "volumeMounts": [
                    {"name": "weights", "mountPath": "/models", "readOnly": True},
                    {"name": "tls", "mountPath": "/tls", "readOnly": True},
                    {"name": "shm", "mountPath": "/dev/shm"},
                ],
            }
        ],
        "volumes": [
            {
                "name": "weights",
                "persistentVolumeClaim": {
                    "claimName": "aharush-models",
                    "readOnly": True,
                },
            },
            {"name": "tls", "secret": {"secretName": service + "-tls"}},
            {
                "name": "shm",
                "emptyDir": {"medium": "Memory", "sizeLimit": f"{8 * tp}Gi"},
            },
        ],
    }


def render(
    tier: str, ns: str, agents: str, hosts: list[str], image: str, offload: int
) -> tuple[list[dict], dict]:
    require(
        name(ns).startswith("aharush-")
        and name(agents).startswith("aharush-")
        and ns != agents,
        "use distinct aharush namespaces",
    )
    require(0 <= offload <= 64, "use 0–64 GiB per replica")
    require(
        not hosts or len(set(map(name, hosts))) == len(hosts) == 3,
        "provide three distinct GPU hostnames",
    )
    objects = []
    pools = {}

    def add(
        api: str,
        kind: str,
        key: str,
        spec: dict,
        labels: dict,
        annotations: dict | None = None,
    ) -> None:
        meta = {"name": key, "namespace": ns, "labels": labels}
        if annotations:
            meta["annotations"] = annotations
        objects.append(
            {
                "apiVersion": api,
                "kind": kind,
                "metadata": meta,
                **({"spec": spec} if spec else {}),
            }
        )

    prefix = "aharush-" + tier
    common = {"aharush-topology": tier}
    ca = prefix + "-ca"
    add(
        "v1",
        "ConfigMap",
        ca,
        {},
        common,
        {"service.beta.openshift.io/inject-cabundle": "true"},
    )
    peers = [
        {"namespaceSelector": {"matchLabels": {"kubernetes.io/metadata.name": n}}}
        for n in (agents, "openshift-user-workload-monitoring", "openshift-monitoring")
    ]
    add(
        "networking.k8s.io/v1",
        "NetworkPolicy",
        prefix + "-ingress",
        {
            "podSelector": {"matchLabels": common},
            "policyTypes": ["Ingress"],
            "ingress": [{"from": peers, "ports": [{"protocol": "TCP", "port": 8000}]}],
        },
        common,
    )
    for pool, counts in LAYOUT[tier].items():
        service = prefix + "-" + pool
        labels = {**common, "aharush-pool": pool}
        monitor = {**labels, "aharush-scrape": "true"}
        ports = [{"name": "https", "port": 8000, "targetPort": "https"}]
        add(
            "v1",
            "Service",
            service,
            {"selector": labels, "ports": ports},
            monitor,
            {"service.beta.openshift.io/serving-cert-secret-name": service + "-tls"},
        )
        add(
            "monitoring.coreos.com/v1",
            "ServiceMonitor",
            service,
            {
                "selector": {"matchLabels": monitor},
                "endpoints": [
                    {
                        "port": "https",
                        "scheme": "https",
                        "interval": "15s",
                        "path": "/metrics",
                        "tlsConfig": {
                            "serverName": service + "." + ns + ".svc",
                            "ca": {"configMap": {"name": ca, "key": "service-ca.crt"}},
                        },
                    }
                ],
            },
            labels,
        )
        pods: list[str] = []
        for index, count in enumerate(counts):
            if not count:
                continue
            key = service + f"-g{index + 1}"
            match = {**labels, "aharush-group": key}
            selector = (
                {"kubernetes.io/hostname": hosts[index]}
                if hosts
                else {"aharush-gpu-slot": f"gpu-{index + 1}"}
            )
            add(
                "v1",
                "Service",
                key,
                {"selector": match, "ports": ports, "clusterIP": "None"},
                match,
            )
            add(
                "apps/v1",
                "StatefulSet",
                key,
                {
                    "serviceName": key,
                    "replicas": count,
                    "podManagementPolicy": "Parallel",
                    "selector": {"matchLabels": match},
                    "template": {
                        "metadata": {"labels": match},
                        "spec": server(pool, service, selector, image, offload),
                    },
                },
                match,
            )
            pods.extend(f"{key}-{i}" for i in range(count))
        require(len(pods) == REPLICAS[tier][pool], "replica count mismatch")
        pools[pool] = {"namespace": ns, "service": service, "port": 8000, "pods": pods}
    return objects, pools


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--namespace", default="aharush-inference")
    p.add_argument("--agents-namespace", default="aharush-tandem-lab01-run")
    p.add_argument("--gpu-hostnames", nargs=3, default=[])
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--offload-gib", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("deploy"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for tier in REPLICAS:
        objects, pools = render(
            tier,
            a.namespace,
            a.agents_namespace,
            a.gpu_hostnames,
            a.image,
            a.offload_gib,
        )
        (a.out / (tier + ".yaml")).write_text(
            "# Generated by scale-tests/render.py. Deploy one topology at a time.\n"
            + yaml.safe_dump_all(objects, sort_keys=False)
        )
        (a.out / (tier + ".pools.json")).write_text(json.dumps(pools, indent=2) + "\n")
