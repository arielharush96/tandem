"""Offline plan by default. Cluster access requires an explicit mode and site."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import uuid
from .collect import aggregate, queries, preflight_metrics, boundaries
from .config import HARNESSES, REPLICAS, DEFAULT_TASKS, plan, require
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
    args = parser.parse_args(argv)
    live = args.execute or args.preflight
    if live and not (args.site and args.forge_report):
        parser.error("live operations require --site and --forge-report")
    harnesses = HARNESSES if args.harness == "all" else (args.harness,)
    run = "aharush-" + uuid.uuid4().hex[:16]
    out = args.results_root / tier / run
    samples: list[dict] = []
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
        out.mkdir(parents=True, exist_ok=False)
        save(
            out / "plan.json",
            {
                "tier": tier,
                "replicas": REPLICAS[tier],
                "fleet_count": len(fleets),
                "harnesses": harnesses,
                "repetitions": args.repetitions,
                "sizes": args.sizes,
                "cohorts": {
                    str(f.n): [asdict(j) for j in f.assignments]
                    for f in fleets
                    if f.harness == harnesses[0] and f.repetition == 1
                },
            },
        )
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
            for fleet in fleets:
                folder = out / fleet.label
                folder.mkdir()
                entry = {
                    "harness": fleet.harness,
                    "n": fleet.n,
                    "repetition": fleet.repetition,
                    "status": "failed",
                }
                samples.append(entry)
                print(fleet.label, flush=True)
                try:
                    cluster.preflight(tier, report, fleet.n)
                    entry.update(execute(cluster, fleet, folder))
                    entry["status"] = "ok"
                except Exception as exc:
                    entry["error"] = str(exc)
                    raise
                finally:
                    save(
                        out / "summary.json",
                        {
                            "samples": samples,
                            "statistics": aggregate(samples),
                            "saturation_candidates": boundaries(samples),
                        },
                    )
        finally:
            lock.cleanup()
        save(out / "complete.json", {"fleets": len(samples)})
        return 0
    except Exception as exc:
        print(f"STOPPED {tier}: {exc}", file=sys.stderr)
        return 1
