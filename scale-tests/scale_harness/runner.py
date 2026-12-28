"""Offline plan by default. Cluster access requires an explicit mode and site."""

import signal
import hashlib
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import uuid
from .collect import aggregate, queries, preflight_metrics, boundaries
from .config import MODELS, HARNESSES, REPLICAS, DEFAULT_TASKS, plan, require
from .fleet import Inventory, configmap, execute
from .safety import Cluster, validate, verify_report


def save(path: Path, value: object) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(tier: str, argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"{tier} live scaling. Default is offline planning."
    )
    modes = parser.add_mutually_exclusive_group()
    for mode in ("dry-run", "preflight", "execute"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--site", type=Path)
    parser.add_argument(
        "--pools",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "deploy" / (tier + ".pools.json"),
    )
    parser.add_argument("--forge-report", type=Path)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--harness", choices=(*HARNESSES, "all"), default="all")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[4, 64, 128, 256, 512, 544]
    )
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--results-root", type=Path, default=Path("results/scale"))
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume an interrupted run directory by skipping fleets already marked ok.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Abort the sweep on the first failed fleet instead of continuing to map saturation.",
    )
    args = parser.parse_args(argv)
    live = args.execute or args.preflight
    if live and not (args.site and args.forge_report):
        parser.error("live operations require --site and --forge-report")
    harnesses = HARNESSES if args.harness == "all" else (args.harness,)
    run = "aharush-" + uuid.uuid4().hex[:16]
    latest: dict[tuple[str, int, int], dict] = {}
    site: dict = {}
    report: dict = {}
    completed: set[tuple[str, int, int]] = set()
    if args.resume:
        out = args.resume
    else:
        out = args.results_root / tier / run

    def _terminate(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate)

    try:
        fleets = list(
            plan(tier, harnesses, tuple(args.sizes), args.repetitions, args.tasks)
        )
        maximum = max(args.sizes)
        if args.site:
            site = json.loads(args.site.read_text())
            site["pools"] = json.loads(args.pools.read_text())
            validate(site, tier, harnesses, maximum)
            queries(site, tier, run)
            if args.forge_report:
                report = json.loads(args.forge_report.read_text())
                verify_report(site, report)
        manifest = {
            "tier": tier,
            "replicas": REPLICAS[tier],
            "models": MODELS,
            "fleet_count": len(fleets),
            "harnesses": list(harnesses),
            "repetitions": args.repetitions,
            "sizes": args.sizes,
            "cohorts": {
                str(f.n): [asdict(j) for j in f.assignments]
                for f in fleets
                if f.harness == harnesses[0] and f.repetition == 1
            },
            "tasks_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
            "site_sha256": hashlib.sha256(
                json.dumps(site, sort_keys=True).encode()
            ).hexdigest(),
            "installation": report.get("installation_id"),
        }
        expected = {(f.harness, f.n, f.repetition) for f in fleets}
        if args.resume:
            require(
                (out / "plan.json").is_file()
                and json.loads((out / "plan.json").read_text()) == manifest,
                "resume plan mismatch or legacy plan: check tier, tasks, sizes and site",
            )
            summary_path = out / "summary.json"
            if summary_path.exists():
                for sample in json.loads(summary_path.read_text())["samples"]:
                    key = (sample["harness"], sample["n"], sample["repetition"])
                    require(key in expected, "unexpected sample in resume summary")
                    latest[key] = sample
                completed = {
                    key for key, value in latest.items() if value["status"] == "ok"
                }
        else:
            out.mkdir(parents=True, exist_ok=False)
            save(out / "plan.json", manifest)
        print(
            f"{tier}: {len(fleets)} fleets, {sum(f.n for f in fleets)} tasks. {out}",
            flush=True,
        )
        if not live:
            print("OFFLINE PLAN ONLY. No runtime or cluster checks performed.")
            return 0
        require(os.environ.get("THANOS_TOKEN"), "THANOS_TOKEN required")
        cluster = Cluster(site)
        cluster.preflight(tier, report, maximum)
        preflight_metrics(site, tier)
        if args.preflight:
            print("Foundation and topology checks passed. No fleet dispatched.")
            return 0
        lock = Inventory(cluster, run, out)
        lock.create(configmap(cluster.ns, run, "aharush-scaling-lock", {"sweep": run}))
        try:
            if args.resume and (out / "complete.json").exists():
                (out / "complete.json").rename(out / f"previous-completion-{run}.json")
            for fleet in fleets:
                if (fleet.harness, fleet.n, fleet.repetition) in completed:
                    print(f"SKIP {fleet.label} (already ok)", flush=True)
                    continue
                folder = out / fleet.label
                if folder.exists():
                    folder = out / f"{fleet.label}-retry-{uuid.uuid4().hex[:6]}"
                folder.mkdir()
                entry = {
                    "harness": fleet.harness,
                    "n": fleet.n,
                    "repetition": fleet.repetition,
                    "status": "failed",
                }
                entry["directory"] = folder.name
                latest[fleet.harness, fleet.n, fleet.repetition] = entry
                print(fleet.label, flush=True)
                try:
                    cluster.preflight(tier, report, fleet.n)
                    entry.update(execute(cluster, fleet, folder))
                    entry["status"] = "ok"
                    if (
                        entry["failed_agents"]
                        or entry["http_errors"]
                        or entry["skew_exceeded"]
                        or entry["peak"] != fleet.n
                    ):
                        entry["status"] = "saturated"

                except Exception as exc:
                    entry["error"] = str(exc)
                    print(
                        f"FAILED {fleet.label}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    raise
                finally:
                    samples = list(latest.values())
                    save(folder / "attempt.json", entry)
                    save(
                        out / "summary.json",
                        {
                            "samples": samples,
                            "statistics": aggregate(samples),
                            "saturation_candidates": boundaries(samples),
                        },
                    )
                if args.stop_on_error and entry["status"] != "ok":
                    return 1
        finally:
            lock.cleanup()
        samples = list(latest.values())
        failed_count = sum(1 for s in samples if s["status"] != "ok")
        save(
            out / "complete.json",
            {
                "fleets": len(samples),
                "ok": len(samples) - failed_count,
                "failed": failed_count,
            },
        )
        return int(failed_count > 0)
    except Exception as exc:
        print(f"STOPPED {tier}: {exc}", file=sys.stderr)
        return 1
