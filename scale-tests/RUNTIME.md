# Live workload runtime interface

The controller mounts `worker.py` and `inference.py` into each agent Pod. A site image must include Python 3.11+, the selected agent, the readiness probe's `test` command and a trusted executable at `/opt/lab/task`. This executable is an integration point defined by this runner. It is **not supplied** by the upstream replay images or the current Forge foundation.

## Data and grading

[The catalog](tasks.json) contains unique benchmark keys per family. It was sampled with Python 3.11, random seed 36, from sorted unique IDs, in the following order. The ID file is the fixed input for each sweep. No prompts, solutions or recorded model responses are bundled.

| Family | Source | Requested environment |
|---|---|---|
| swe | 180 instance IDs from local SWE-bench test Parquet | Exact task repository and base commit, independent patch evaluation with task-specific tests |
| research | 139 query IDs from [BrowseComp-Plus shard 0](https://huggingface.co/datasets/Tevatron/browsecomp-plus/tree/144cff8e35b5eaef7e526346aa60774a9deb941f/data) | Real index, document retrieval and independent answer judge |
| pa | 120 IDs from the local AppWorld test_normal split | Isolated initial databases, live application APIs and AppWorld test tracker |
| cs | 37 IDs each from [Tau2 airline, retail and telecom](https://github.com/sierra-research/tau2-bench/tree/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains) interleaved as domain/id | One fresh simulated customer and policy state, official reward evaluator |

This is a live benchmark cohort. It does not establish a mapping to specific historical Exgentic trace sessions. The research subset is from one shard. Verify corpus versions against the deployed backends. Run judge and user-simulator inference separately from the measured pool. The [Exgentic SWE runner](https://github.com/Exgentic/exgentic/blob/ae8d10f7f1e29d2b08d8a5d41bafa16836004998/src/exgentic/benchmarks/swebench/swebench_benchmark.py) assumes Docker access. Use isolated task environments and a trusted grading boundary. Never mount the host daemon socket, expose grader credentials to agents or reuse Forge operator credentials.

## Runtime protocol

Each invocation receives one JSON object on stdin, returns one JSON object on stdout and exits nonzero on failure. Input fields are `harness`, `family`, `task`, `workspace`, `node`, `pool`, `model`, `endpoint`, `temperature` and `subagents`. Only the unique workspace is authorized for this assignment. Treat task IDs and model text as untrusted data. The runtime is responsible for recording the sandbox UID, proving placement and freshness, and expiring any orphaned leases.

1. **prepare** receives the additional `provider_url` field. Provision a new OpenShell sandbox on the assigned node, bind the task's actual tools, then start and verify the selected harness with subagents disabled. It must be ready before returning. Return the assignment fields plus `fresh: true` and the initial benchmark `prompt`. The harness remains running for the next phase. A child daemon must detach inherited stdout and stderr from the lifecycle command.
2. The worker calls the selected harness exactly once. For OpenClaw use the local Responses gateway on port 18790 with `openclaw/perf_agent`. For Hermes use the local chat completions API on port 8642 and the workspace as the Hermes session ID. Both gateways use the scoped `AGENT_TOKEN`. Configure their upstream model as the exact assigned ID and their provider URL as the supplied local URL. Claude Code runs in print mode with JSON output and its Messages base URL set by the worker. Restrict its tool permissions and route all execution to the assigned sandbox. Confirm Messages compatibility and disable auxiliary model substitutions. The worker enforces temperature zero, proxies only the assigned model to the TLS Service, and reads the OpenShift service CA. Optional `MODEL_TOKEN` is used only for upstream requests. Never use a general-purpose Secret for the runtime.
3. **grade** receives the assignment plus the harness response in `answer`. Grade the actual post-task state. Return a boolean `passed` and an object `telemetry` with measured nonnegative numbers for `turns`, `compactions`, `llm_seconds`, `queue_seconds`, `tool_seconds`, `host_seconds`, `prefix_hits`, and `prefix_queries`. The worker adds request counts, target and event timestamps. A valid wrong answer has `passed: false`. Missing evidence or a grader failure must cause a nonzero exit. Never substitute process exit status for a score.
4. **close** runs even after partial preparation. Stop only this assignment, release its sandbox and backend state, verify removal and return `{"clean":true}`. It must be idempotent, handle interruption and finish before Pod termination. A failed close invalidates the fleet.

Verify that all three runtimes retain their intended context, compaction and tool behavior. Test a correct and an incorrect task against each grader before publishing any pass@1 result. The controller's local tests use doubles and do not certify the images, GPU throughput, benchmark versions or cluster configuration.
