"""Synchronized Prometheus windows and per-fleet evidence."""

import json
import math
import os
from pathlib import Path
import re
import ssl
import time
from statistics import mean, stdev
from urllib.parse import urlencode
import urllib.request
from .config import REPLICAS, require


def queries(site: dict, tier: str, run: str) -> dict[str, str]:
    result = {}
    for pool in REPLICAS[tier]:
        spec = site["pools"][pool]
        pods = json.dumps("|".join(re.escape(p) for p in spec["pods"]))
        selector = "namespace=" + json.dumps(spec["namespace"]) + ",pod=~" + pods
        for metric in (
            "num_requests_running",
            "num_requests_waiting",
            "kv_cache_usage_perc",
            "prefix_cache_hits_total",
            "prefix_cache_queries_total",
            "num_preemptions_total",
            "request_success_total",
            "prompt_tokens_total",
            "generation_tokens_total",
            "time_to_first_token_seconds_bucket",
            "inter_token_latency_seconds_bucket",
            "request_queue_time_seconds_bucket",
        ):
            result[pool + "_" + metric] = "vllm:" + metric + "{" + selector + "}"
    nodes = json.dumps(
        "|".join(re.escape(p) for p in site["gpus"][: 2 if tier == "t3" else 3])
    )
    for metric in (
        "PROF_PIPE_TENSOR_ACTIVE",
        "PROF_DRAM_ACTIVE",
        "DEV_MEM_COPY_UTIL",
        "DEV_FB_USED",
        "PROF_NVLINK_TX_BYTES",
        "PROF_NVLINK_RX_BYTES",
    ):
        result[metric] = "DCGM_FI_" + metric + "{Hostname=~" + nodes + "}"
    for metric in (
        "cpu_usage_seconds_total",
        "cpu_cfs_throttled_seconds_total",
        "memory_rss",
        "memory_working_set_bytes",
        "network_receive_bytes_total",
        "network_transmit_bytes_total",
        "fs_reads_bytes_total",
        "fs_writes_bytes_total",
    ):
        # Scope to the dedicated run namespace with container!="" so both agent pods
        # and OpenShell sandbox pods are captured without pod-level summary duplicates.
        result[metric] = (
            "container_"
            + metric
            + "{namespace="
            + json.dumps(site["namespace"])
            + ',container!=""}'
        )
    extras = (
        ("router_balance", "kv_offload", "kv_reload", "kv_host_bytes")
        if site.get("distributed")
        else ()
    )
    for key in (
        *extras,
        "node_cpu",
        "kubelet",
        "apiserver",
        "oom",
        "evictions",
        "scheduling",
    ):
        query = site["queries"][key]
        require(
            isinstance(query, str)
            and query.strip()
            and not query.startswith("REPLACE"),
            f"missing scoped query for {key}",
        )
        result[key] = query.replace("$RUN", run)
    return result


def fetch(site: dict, query: str, begin: float, end: float) -> dict:
    params = urlencode(
        {
            "query": query,
            "start": begin,
            "end": end,
            "step": max(15, math.ceil((end - begin) / 1500)),
        }
    )
    request = urllib.request.Request(
        site["thanos"] + "/api/v1/query_range?" + params,
        headers={"Authorization": "Bearer " + os.environ["THANOS_TOKEN"]},
    )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args: object, **kwargs: object) -> None:
            return None

    client = urllib.request.build_opener(
        NoRedirect(),
        urllib.request.HTTPSHandler(
            context=ssl.create_default_context(cafile=site.get("ca_file"))
        ),
    )
    with client.open(request, timeout=60) as response:
        data = json.load(response)
    require(
        data["status"] == "success"
        and any(
            math.isfinite(float(v))
            for series in data["data"]["result"]
            for _, v in series["values"]
        ),
        "missing, partial or invalid metric",
    )
    return data


def collect(
    site: dict, tier: str, run: str, out: Path, begin: float, end: float
) -> None:
    all_queries = queries(site, tier, run)
    errors = {}
    for key, q in all_queries.items():
        try:
            # Cap series per request for fleet-wide cAdvisor and histogram ranges.
            window = 3600
            for i in range(max(1, math.ceil((end - begin) / window))):
                left = begin + i * window
                data = fetch(site, q, left, min(end, left + window))
                (out / f"{key}-{i:02}.json").write_text(json.dumps(data))
                del data
        except Exception as exc:
            errors[key] = str(exc)
    (out / "errors.json").write_text(json.dumps(errors, indent=2))
    # Fail the fleet only on total telemetry blackout; partial Thanos hiccups are logged in errors.json.
    require(
        len(errors) < len(all_queries),
        f"all metrics failed: {', '.join(errors)}",
    )


def summarize(rows: list[dict], start: float) -> dict:
    def pcts(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        ordered = sorted(values)
        return {
            f"p{pct}": ordered[math.ceil(len(ordered) * pct / 100) - 1]
            for pct in (50, 95, 99)
        }

    require(rows, "empty fleet")
    events: list[tuple[float, int]] = []
    arrivals: dict[int, int] = {}
    pod_reasons: dict[str, int] = {}
    breakdown: dict[str, list[float]] = {
        "llm_seconds": [],
        "queue_seconds": [],
        "tool_seconds": [],
        "host_seconds": [],
    }
    requests = 0
    http_errors = 0
    oom_killed = 0
    failed_agents = 0
    total_compactions = 0
    prefix_hits = 0
    prefix_queries = 0

    for row in rows:
        begin = row["begin"]
        end = row["end"]
        require(
            type(row["passed"]) is bool
            and isinstance(begin, (int, float))
            and isinstance(end, (int, float))
            and math.isfinite(begin)
            and math.isfinite(end)
            and start - 30 <= begin <= end <= begin + 90000,
            "invalid grade or timing",
        )
        reason = str(row.get("pod_reason", "Succeeded"))
        pod_reasons[reason] = pod_reasons.get(reason, 0) + 1
        failed = reason != "Succeeded" or bool(row.get("agent_error"))
        if failed:
            failed_agents += 1
        if reason == "OOMKilled":
            oom_killed += 1

        events.extend([(begin, 1), (end, -1)])
        stats = row.get("telemetry")
        req_log = row.get("requests_log", [])

        if stats is not None:
            for key in (
                "requests",
                "turns",
                "compactions",
                "llm_seconds",
                "queue_seconds",
                "tool_seconds",
                "host_seconds",
                "prefix_hits",
                "prefix_queries",
            ):
                v = stats[key]
                require(
                    type(v) in (int, float) and math.isfinite(v) and v >= 0,
                    f"invalid {key}",
                )
            require(
                stats["model"] == row["model"]
                and stats["endpoint"] == row["endpoint"],
                "live inference unverified",
            )
            if not failed:
                require(
                    stats["requests"] >= 1 and stats["turns"] >= 1,
                    "live inference unverified",
                )
            require(
                len(req_log) == stats["requests"]
                and stats["prefix_hits"] <= stats["prefix_queries"],
                "inconsistent request or prefix counts",
            )
            total_compactions += int(stats["compactions"])
            prefix_hits += int(stats["prefix_hits"])
            prefix_queries += int(stats["prefix_queries"])
            if stats["turns"] >= 1:
                for key in breakdown:
                    breakdown[key].append(float(stats[key]))

        for event in req_log:
            ev_begin = event["begin"]
            ev_end = event["end"]
            require(
                isinstance(event.get("status"), int) and ev_begin <= ev_end,
                "invalid request timing",
            )
            if "first_byte" in event:
                require(
                    ev_begin <= event["first_byte"] <= ev_end,
                    "invalid request timing",
                )
            if event["status"] != 200:
                http_errors += 1
            second = int(ev_begin)
            arrivals[second] = arrivals.get(second, 0) + 1
            requests += 1

    live = peak = 0
    timeline = []
    for ts, delta in sorted(events):
        live += delta
        peak = max(live, peak)
        timeline.append([ts, live])
    duration = timeline[-1][0] - timeline[0][0]
    by_family = {}
    for family in sorted({row["family"] for row in rows}):
        group = [row for row in rows if row["family"] == family]
        times = [float(row["end"] - row["begin"]) for row in group]
        by_family[family] = {
            "n": len(group),
            "pass_at_1": mean(int(r["passed"]) for r in group),
            "oom_killed": sum(
                1 for r in group if r.get("pod_reason") == "OOMKilled"
            ),
            "failed": sum(
                1
                for r in group
                if r.get("pod_reason", "Succeeded") != "Succeeded"
                or bool(r.get("agent_error"))
            ),
            "duration_seconds": pcts(times),
        }
    return {
        "families": by_family,
        "live": timeline,
        "arrivals_per_second": sorted(arrivals.items()),
        "peak": peak,
        "duration": duration,
        "requests_per_second": requests / duration if duration > 0 else 0.0,
        "pass_at_1": mean(int(x["passed"]) for x in rows),
        "launch_skew": max(x["begin"] for x in rows) - min(x["begin"] for x in rows),
        "pod_reasons": pod_reasons,
        "oom_killed": oom_killed,
        "failed_agents": failed_agents,
        "total_requests": requests,
        "http_errors": http_errors,
        "total_compactions": total_compactions,
        "prefix_cache_hit_rate": (
            prefix_hits / prefix_queries if prefix_queries > 0 else None
        ),
        "latency_breakdown_seconds": {k: pcts(v) for k, v in breakdown.items()},
    }


def aggregate(samples: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for sample in samples:
        if sample["status"] == "ok":
            groups.setdefault(f"{sample['harness']}-{sample['n']}", []).append(sample)
    result = {}
    for key, rows in groups.items():
        stats = {}
        for field in (
            "duration",
            "peak",
            "requests_per_second",
            "pass_at_1",
            "launch_skew",
            "oom_killed",
            "failed_agents",
            "http_errors",
            "prefix_cache_hit_rate",
        ):
            values = [
                r[field] for r in rows if field in r and r[field] is not None
            ]
            if values:
                stats[field] = {
                    "mean": mean(values),
                    "stdev": stdev(values) if len(values) > 1 else None,
                    "values": values,
                }
        result[key] = stats
    return result


def fetch(site: dict, query: str, begin: float, end: float) -> dict:
    params = urlencode(
        {
            "query": query,
            "start": begin,
            "end": end,
            "step": max(15, math.ceil((end - begin) / 1500)),
        }
    )
    request = urllib.request.Request(
        site["thanos"] + "/api/v1/query_range?" + params,
        headers={"Authorization": "Bearer " + os.environ["THANOS_TOKEN"]},
    )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args: object, **kwargs: object) -> None:
            return None

    client = urllib.request.build_opener(
        NoRedirect(),
        urllib.request.HTTPSHandler(
            context=ssl.create_default_context(cafile=site.get("ca_file"))
        ),
    )
    with client.open(request, timeout=60) as response:
        data = json.load(response)
    require(
        data["status"] == "success"
        and any(
            math.isfinite(float(v))
            for series in data["data"]["result"]
            for _, v in series["values"]
        ),
        "missing, partial or invalid metric",
    )
    return data


def collect(
    site: dict, tier: str, run: str, out: Path, begin: float, end: float
) -> None:
    all_queries = queries(site, tier, run)
    errors = {}
    for key, q in all_queries.items():
        try:
            # Cap series per request for fleet-wide cAdvisor and histogram ranges.
            window = 3600
            for i in range(max(1, math.ceil((end - begin) / window))):
                left = begin + i * window
                data = fetch(site, q, left, min(end, left + window))
                (out / f"{key}-{i:02}.json").write_text(json.dumps(data))
                del data
        except Exception as exc:
            errors[key] = str(exc)
    (out / "errors.json").write_text(json.dumps(errors, indent=2))
    # Fail the fleet only on total telemetry blackout; partial Thanos hiccups are logged in errors.json.
    require(
        len(errors) < len(all_queries),
        f"all metrics failed: {', '.join(errors)}",
    )


def summarize(rows: list[dict], start: float) -> dict:
    def pcts(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        ordered = sorted(values)
        return {
            f"p{pct}": ordered[math.ceil(len(ordered) * pct / 100) - 1]
            for pct in (50, 95, 99)
        }

    require(rows, "empty fleet")
    events: list[tuple[float, int]] = []
    arrivals: dict[int, int] = {}
    pod_reasons: dict[str, int] = {}
    breakdown: dict[str, list[float]] = {
        "llm_seconds": [],
        "queue_seconds": [],
        "tool_seconds": [],
        "host_seconds": [],
    }
    requests = 0
    http_errors = 0
    oom_killed = 0
    failed_agents = 0
    total_compactions = 0
    prefix_hits = 0
    prefix_queries = 0

    for row in rows:
        begin = row["begin"]
        end = row["end"]
        require(
            type(row["passed"]) is bool
            and isinstance(begin, (int, float))
            and isinstance(end, (int, float))
            and math.isfinite(begin)
            and math.isfinite(end)
            and start - 30 <= begin <= end <= begin + 90000,
            "invalid grade or timing",
        )
        reason = str(row.get("pod_reason", "Succeeded"))
        pod_reasons[reason] = pod_reasons.get(reason, 0) + 1
        failed = reason != "Succeeded" or bool(row.get("agent_error"))
        if failed:
            failed_agents += 1
        if reason == "OOMKilled":
            oom_killed += 1

        events.extend([(begin, 1), (end, -1)])
        stats = row.get("telemetry")
        req_log = row.get("requests_log", [])

        if stats is not None:
            for key in (
                "requests",
                "turns",
                "compactions",
                "llm_seconds",
                "queue_seconds",
                "tool_seconds",
                "host_seconds",
                "prefix_hits",
                "prefix_queries",
            ):
                v = stats[key]
                require(
                    type(v) in (int, float) and math.isfinite(v) and v >= 0,
                    f"invalid {key}",
                )
            require(
                stats["model"] == row["model"]
                and stats["endpoint"] == row["endpoint"],
                "live inference unverified",
            )
            if not failed:
                require(
                    stats["requests"] >= 1 and stats["turns"] >= 1,
                    "live inference unverified",
                )
            require(
                len(req_log) == stats["requests"]
                and stats["prefix_hits"] <= stats["prefix_queries"],
                "inconsistent request or prefix counts",
            )
            total_compactions += int(stats["compactions"])
            prefix_hits += int(stats["prefix_hits"])
            prefix_queries += int(stats["prefix_queries"])
            if stats["turns"] >= 1:
                for key in breakdown:
                    breakdown[key].append(float(stats[key]))

        for event in req_log:
            ev_begin = event["begin"]
            ev_end = event["end"]
            require(
                isinstance(event.get("status"), int) and ev_begin <= ev_end,
                "invalid request timing",
            )
            if "first_byte" in event:
                require(
                    ev_begin <= event["first_byte"] <= ev_end,
                    "invalid request timing",
                )
            if event["status"] != 200:
                http_errors += 1
            second = int(ev_begin)
            arrivals[second] = arrivals.get(second, 0) + 1
            requests += 1

    live = peak = 0
    timeline = []
    for ts, delta in sorted(events):
        live += delta
        peak = max(live, peak)
        timeline.append([ts, live])
    duration = timeline[-1][0] - timeline[0][0]
    by_family = {}
    for family in sorted({row["family"] for row in rows}):
        group = [row for row in rows if row["family"] == family]
        times = [float(row["end"] - row["begin"]) for row in group]
        by_family[family] = {
            "n": len(group),
            "pass_at_1": mean(int(r["passed"]) for r in group),
            "oom_killed": sum(
                1 for r in group if r.get("pod_reason") == "OOMKilled"
            ),
            "failed": sum(
                1
                for r in group
                if r.get("pod_reason", "Succeeded") != "Succeeded"
                or bool(r.get("agent_error"))
            ),
            "duration_seconds": pcts(times),
        }
    return {
        "families": by_family,
        "live": timeline,
        "arrivals_per_second": sorted(arrivals.items()),
        "peak": peak,
        "duration": duration,
        "requests_per_second": requests / duration if duration > 0 else 0.0,
        "pass_at_1": mean(int(x["passed"]) for x in rows),
        "launch_skew": max(x["begin"] for x in rows) - min(x["begin"] for x in rows),
        "pod_reasons": pod_reasons,
        "oom_killed": oom_killed,
        "failed_agents": failed_agents,
        "total_requests": requests,
        "http_errors": http_errors,
        "total_compactions": total_compactions,
        "prefix_cache_hit_rate": (
            prefix_hits / prefix_queries if prefix_queries > 0 else None
        ),
        "latency_breakdown_seconds": {k: pcts(v) for k, v in breakdown.items()},
    }


def fetch(site: dict, query: str, begin: float, end: float) -> dict:
    params = urlencode(
        {
            "query": query,
            "start": begin,
            "end": end,
            "step": max(1, math.ceil((end - begin) / 1500)),
        }
    )
    request = urllib.request.Request(
        site["thanos"] + "/api/v1/query_range?" + params,
        headers={"Authorization": "Bearer " + os.environ["THANOS_TOKEN"]},
    )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args: object, **kwargs: object) -> None:
            return None

    client = urllib.request.build_opener(
        NoRedirect(),
        urllib.request.HTTPSHandler(
            context=ssl.create_default_context(cafile=site.get("ca_file"))
        ),
    )
    with client.open(request, timeout=60) as response:
        data = json.load(response)
    require(
        data["status"] == "success"
        and not data.get("warnings")
        and any(
            math.isfinite(float(v))
            for series in data["data"]["result"]
            for _, v in series["values"]
        ),
        "missing, partial or invalid metric",
    )
    return data


def collect(
    site: dict, tier: str, run: str, out: Path, begin: float, end: float
) -> None:
    errors = {}
    for key, q in queries(site, tier, run).items():
        try:
            # Cap series per request for fleet-wide cAdvisor and histogram ranges.
            window = 3600
            for i in range(max(1, math.ceil((end - begin) / window))):
                left = begin + i * window
                data = fetch(site, q, left, min(end, left + window))
                (out / f"{key}-{i:02}.json").write_text(json.dumps(data))
                del data
        except Exception as exc:
            errors[key] = str(exc)
    (out / "errors.json").write_text(json.dumps(errors, indent=2))
    require(not errors, f"missing metrics: {', '.join(errors)}")


def summarize(rows: list[dict], start: float) -> dict:
    events = []
    arrivals: dict[int, int] = {}
    requests = 0
    for row in rows:
        require(
            type(row["passed"]) is bool
            and start <= row["begin"] < row["end"] <= row["begin"] + 86400,
            "invalid grade or timing",
        )
        events.extend([(row["begin"], 1), (row["end"], -1)])
        stats = row["telemetry"]
        for key in (
            "requests",
            "turns",
            "compactions",
            "llm_seconds",
            "queue_seconds",
            "tool_seconds",
            "host_seconds",
            "prefix_hits",
            "prefix_queries",
        ):
            v = stats[key]
            require(
                type(v) in (int, float) and math.isfinite(v) and v >= 0,
                f"invalid {key}",
            )
        require(
            stats["requests"] >= 1
            and stats["turns"] >= 1
            and stats["model"] == row["model"]
            and stats["endpoint"] == row["endpoint"],
            "live inference unverified",
        )
        require(
            len(row["requests_log"]) == stats["requests"]
            and stats["prefix_hits"] <= stats["prefix_queries"],
            "inconsistent request or prefix counts",
        )
        for event in row["requests_log"]:
            require(
                event["status"] == 200
                and row["begin"]
                <= event["begin"]
                <= event["first_byte"]
                <= event["end"]
                <= row["end"],
                "invalid request timing",
            )
            second = int(event["begin"])
            arrivals[second] = arrivals.get(second, 0) + 1
        requests += stats["requests"]
    live = peak = 0
    timeline = []
    for ts, delta in sorted(events):
        live += delta
        peak = max(live, peak)
        timeline.append([ts, live])
    require(events, "empty fleet")
    duration = timeline[-1][0] - timeline[0][0]
    by_family = {}
    for family in sorted({row["family"] for row in rows}):
        group = [row for row in rows if row["family"] == family]
        times = sorted(row["end"] - row["begin"] for row in group)
        by_family[family] = {
            "n": len(group),
            "pass_at_1": mean(int(r["passed"]) for r in group),
            "duration_seconds": {
                f"p{pct}": times[math.ceil(len(times) * pct / 100) - 1]
                for pct in (50, 95, 99)
            },
        }
    return {
        "families": by_family,
        "live": timeline,
        "arrivals_per_second": sorted(arrivals.items()),
        "peak": peak,
        "duration": duration,
        "requests_per_second": requests / duration,
        "pass_at_1": mean(int(x["passed"]) for x in rows),
        "launch_skew": max(x["begin"] for x in rows) - min(x["begin"] for x in rows),
    }




def preflight_metrics(site: dict, tier: str) -> None:
    end = time.time()
    for key, query in queries(site, tier, "aharush-probe").items():
        if (
            key.endswith("_num_requests_running")
            or key.startswith(("PROF_", "DEV_"))
            or key in ("node_cpu", "apiserver", "kubelet")
        ):
            try:
                data = fetch(site, query, end - 180, end)
                series = data["data"]["result"]
                if key.endswith("_num_requests_running"):
                    pods = site["pools"][key.split("_")[0]]["pods"]
                    require(
                        {r["metric"]["pod"] for r in series} == set(pods),
                        "incomplete vLLM scrape targets",
                    )
                if key.startswith(("PROF_", "DEV_")):
                    nodes = site["gpus"][: 2 if tier == "t3" else 3]
                    for node in nodes:
                        require(
                            len(
                                {
                                    r["metric"]["gpu"]
                                    for r in series
                                    if r["metric"]["Hostname"] == node
                                }
                            )
                            == 8,
                            f"incomplete GPU coverage on {node}",
                        )
            except Exception as exc:
                raise RuntimeError(f"monitoring preflight {key}: {exc}") from exc


def boundaries(samples: list[dict]) -> list[dict]:
    """Suggest confirmation points only. A throughput plateau does not identify the bottleneck."""
    previous: dict[str, tuple[int, float]] = {}
    flags = []
    for key, stats in aggregate(samples).items():
        h, n = key.rsplit("-", 1)
        rate = stats["requests_per_second"]["mean"]
        if h in previous:
            low, old = previous[h]
            if rate <= old:
                flags.append(
                    {
                        "harness": h,
                        "lower": low,
                        "upper": int(n),
                        "reason": "mean request rate stopped increasing",
                    }
                )
        previous[h] = (int(n), rate)
    return flags
