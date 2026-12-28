# Live RHOAI scaling sweeps

**Readiness** — offline planning and deployment rendering work locally. Live execution still depends on the site, live runtime images and grading integration described below. No image in this repository or the linked PR implements the entire runtime interface. Do not run a live sweep with the replay images.

The independent Python entrypoints replace the previous scale wrappers. Existing simulator commands outside this directory are unchanged. No entrypoint deploys a topology, installs Forge, starts a cluster sweep by default or falls back to a mock model.

## Offline use

Run from the repository root using Python 3.11+ and the repository dependencies.

```bash
python3 scale-tests/run_t1.py --dry-run
python3 scale-tests/run_t2.py --dry-run
python3 scale-tests/run_t3.py --dry-run
python3 scale-tests/run_t3.py --sizes 4 --repetitions 1 --harness openclaw --dry-run
python3 -m pytest -q tests/test_live_scale.py
```

Each plan under `results/scale/<tier>/aharush-*/plan.json` contains per-N assignments. Default execution order is OpenClaw, Hermes, Claude Code, separately. Each harness uses 4, 64, 128, 256, 512, 544 agents and 10 fresh fleets per point. This gives 180 fleets per topology and 540 across the study. 544 is a concrete first point above 512, not an asserted failure boundary. Override `--sizes` for targeted confirmation. The runner stays within that list. Infrastructure, ownership, cleanup and required telemetry failures stop the sweep. Agent failures, HTTP errors and insufficient overlap or skew are recorded as saturation candidates. The sweep continues by default. Use `--stop-on-error` to stop at the first affected fleet.

The exact family weights take priority over the approximate heavy/interactive split. SWE + research is 58% before rounding. The same nested task cohorts are used across models, harnesses and repetitions. This measures repeatability on fixed assignments. Random seeds, cache state and background activity need separate experimental controls. Model replicas stay warm between fleets.

## Deploying a single inference topology

Use only one YAML at a time in a dedicated, already provisioned test environment. These are native OpenShift StatefulSets and Services for vLLM on RHOAI. They do not create KServe or llm-d resources. No manifest alters nodes, namespaces, SCCs, RBAC, existing PVCs or Forge infrastructure.

| File | GPU worker 1 | GPU worker 2 | GPU worker 3 | Total |
|---|---|---|---|---|
| [T1](deploy/t1.yaml) | 2 large | 2 large | 2 large | 6 × TP4 = 24 GPUs |
| [T2](deploy/t2.yaml) | 8 small | 8 small | 8 small | 24 × TP1 = 24 GPUs |
| [T3](deploy/t3.yaml) | 2 large | 1 large + 4 small | Unused | 3 × TP4 + 4 × TP1 = 16 GPUs |

T3 assigns SWE and research to the large Service and AppWorld and Tau2 to the small Service. The pool inventories beside each YAML give the runner exact Service names and pod ordinals. The Service within each pool uses ordinary Kubernetes routing. Prefix caching is enabled at each replica. Distributed prefix-aware routing requires separate infrastructure and validation. The optional `--offload-gib` setting enables native vLLM CPU KV offload per replica. Validate model and runtime compatibility separately before comparing offload with the baseline.

Each GPU worker needs eight available 80 GB H100 GPUs. The checked-in files expect each slot label `aharush-gpu-slot=gpu-1`, `gpu-2`, `gpu-3` on exactly one worker. To use existing hostname labels without changing nodes, render into a new directory. Substitute the three actual hostnames in the same order as the site file.

```bash
python3 scale-tests/render.py --gpu-hostnames gpu-a gpu-b gpu-c \
  --namespace aharush-inference --agents-namespace aharush-tandem-lab01-run \
  --out results/aharush-inference
```

- Prestage the precise [large FP8 weights](https://huggingface.co/RedHatAI/Qwen3.5-122B-A10B-FP8-dynamic) and [small FP8 weights](https://huggingface.co/RedHatAI/Qwen3.6-35B-A3B-FP8) under `large/` and `small/` on the shared `aharush-models` claim in the inference namespace. Each directory must be a complete offline model snapshot, including tokenizer and configuration. The claim must support simultaneous read-only mounts on multiple nodes. Record model revisions with the study. The runner verifies served names and arguments, not weight contents.
- The small model uses the published FP8 suffix to match the plan's memory budget. The default [Red Hat AI Inference 3.5.0 CUDA image](https://docs.redhat.com/en/documentation/red_hat_ai_inference/3.5/html/release_notes/rhaii-350-ga-release-notes_release-notes) is a versioned example. Use `--image` for a validated, digest-pinned image. Check pull access, taints, GPU operator, quotas and 262144-token startup on the real hardware. See the [vLLM options](https://docs.vllm.ai/en/v0.24.0/configuration/engine_args/).
- Services use OpenShift serving certificates. The user workload monitoring operator must support ServiceMonitor, trust the injected CA and scrape HTTPS targets. Check namespace ingress and egress policies, including Forge policies. The baseline uses namespace isolation and TLS. Do not expose the model Services externally.
- The cluster must expose Thanos and the requested DCGM profiling counters on all active GPU ranks. Verify label names, scrape intervals and PromQL against the site. A shorter query step does not increase scrape resolution. The runner checks current coverage, saves raw ranges and rejects missing mandatory results. Distributed runs additionally require `distributed: true` with scoped queries for `router_balance`, `kv_offload`, `kv_reload` and `kv_host_bytes`. This flag only adds measurements.

## Live prerequisites and execution sequence

1. Review the [Forge PR #598 project](https://github.com/openshift-psap/forge/tree/0c0899b6d626320ae92c2e214a9549a2f3a32198/projects/agentic_performance_lab). Its current checkpoint provides the controller, Gateway, workspace and **one** backend sandbox. Use the full `admin-foundation-readiness.json` with status `READY_BACKEND_SANDBOX`, target, installation ID and review hash. The runner does not invoke Forge cleanup.
2. Prepare separate digest-pinned runtime images implementing [the live image interface](RUNTIME.md). The [upstream lab](https://github.com/openshift-psap/agentic-performance-lab/tree/9c6dd684385925f509a3ce5c507bfa63303ac020) supplies replay integrations. Its recorded model and tool paths do not produce live grades. The task catalog supplies IDs only. Check all referenced tasks, indexes, independent evaluators, backend storage and sandbox policies before dispatch.
3. Copy [site.example.json](site.example.json) outside source control. Fill in the explicit kubeconfig, context, expected API server, reviewed Forge hash, worker names, image digests, scoped runtime Secret name, resource budgets, Thanos address and monitoring selectors. Keep tokens out of JSON. Set `THANOS_TOKEN` on the authorized runner and optionally set `ca_file` in the site file. Use the same operator identity as the Forge report. Set a site-specific `max_agents` and verify spare capacity. At N=544 the busiest agent worker needs 364 pod slots for pairs alone. Node allocatable pod count is an upper bound. Independently verify free slots, CPU, RAM, PIDs, IPs, storage and quota.
4. After authorization for the specific operation, use only the designated cluster's iTerm MCP session. A read-only check uses the selected entrypoint with `--preflight --site SITE.json --forge-report REPORT.json`. Pass `--pools PATH` for a custom rendering. It verifies the foundation, model topology and monitoring, without launching runtime images. It cannot validate task grading or cache behavior.
5. With explicit execution authorization, select `--execute` instead of `--preflight`. Start with `--sizes 4 --harness openclaw --repetitions 1`, then test each other harness independently before the full matrix. Use the same size controls during preflight. Full sweeps intentionally require a separate invocation per topology.

Every fleet creates a uniquely named ConfigMap and one single-use Pod per assignment. A namespace lock excludes overlapping sweeps in that namespace. The runner waits for all preparation probes and publishes a future UTC launch epoch through a mounted ConfigMap. Ensure clocks are synchronized. Agents more than 60 seconds late fail. The 24-hour limit covers the agent loop, with separate provisioning, grading and cleanup windows. The launcher requires observed overlap of N agents and limits launch skew. It never restarts shared backends.

The results directory contains the plan, assignment and creation inventories, per-agent grade and inference timing records, metric ranges, live-agent timeline, per-family durations and pass@1, failure reports and a cross-repetition summary. The plateau heuristic flags a non-increasing mean request rate for confirmation. It does not diagnose bottlenecks. Inspect partial outputs after a failure. A completed sweep with affected fleets writes `complete.json` and exits nonzero. Check its failed count.

Use `--resume DIRECTORY` with the same execution settings to retry incomplete or affected fleets. The runner checks the saved plan, task catalog, site and pool configuration, and Forge installation. Older plans lacking these fields require a fresh run. The latest attempt counts once per sample. Earlier attempts remain in their own directories.

For a routed pool, configure either `router_prefix` or `router_pods`. Before releasing the barrier one worker per routed pool sends a one-token chat request and checks the returned model ID. This warms the router and is excluded from worker request counts. Raw Prometheus ranges include preparation. The check cannot distinguish replicas serving the same model alias.

Cleanup compares recorded UIDs, run labels, explicit names and namespaces before deletion. An interrupted API request, hard kill, pod eviction or failed backend reset can leave resources behind. Check the per-run inventory and site sandbox leases before another run. Never delete by broad labels. Do not use the previous skip-check environment variable or the old replay flags.
