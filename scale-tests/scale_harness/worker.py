"""Mounted read-only in a single-use, site-supplied live agent image."""

import json
import os
import signal
from pathlib import Path
import subprocess
import time
import urllib.request

if __package__:
    from .inference import BASE, observe
else:
    from inference import BASE, observe  # type: ignore[no-redef,import-not-found]

ROOT = Path("/etc/aharush")
READY = Path("/tmp/aharush-ready")


def lifecycle(phase: str, assignment: dict, **extra: object) -> dict:
    # Site integration owns benchmark-specific data, OpenShell and independent graders.
    proc = subprocess.run(
        ["/opt/lab/task", phase],
        input=json.dumps({**assignment, **extra}),
        text=True,
        capture_output=True,
        timeout=900,
    )
    if proc.returncode:
        raise RuntimeError(f"{phase} failed ({proc.returncode})")
    return json.loads(proc.stdout)


def drive(job: dict, prompt: str) -> dict:
    h = job["harness"]
    if h == "claude_code":
        env = {
            **{
                k: os.environ[k]
                for k in (
                    "PATH",
                    "HOME",
                    "LANG",
                    "NODE_EXTRA_CA_CERTS",
                    "CLAUDE_CONFIG_DIR",
                )
                if k in os.environ
            },
            "ANTHROPIC_BASE_URL": BASE,
            "ANTHROPIC_AUTH_TOKEN": "loopback",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }
        proc = subprocess.run(
            ["claude", "-p", "--model", job["model"], "--output-format", "json"],
            env=env,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=86400,
        )
        if proc.returncode:
            raise RuntimeError("Claude Code failed")
        answer = json.loads(proc.stdout)
        if answer.get("is_error") or not answer.get("result"):
            raise RuntimeError("missing Claude Code result")
        return answer
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["AGENT_TOKEN"],
    }
    if h == "openclaw":
        url = "http://127.0.0.1:18790/v1/responses"
        body = {"model": "openclaw/perf_agent", "input": prompt, "stream": False}
    elif h == "hermes":
        url = "http://127.0.0.1:8642/v1/chat/completions"
        headers["X-Hermes-Session-Id"] = job["workspace"]
        body = {
            "model": "hermes-agent",
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
    else:
        raise ValueError("unknown harness")
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        request, timeout=86400
    ) as response:
        answer = json.load(response)
    if answer.get("error") or not (
        answer.get("choices") if h == "hermes" else answer.get("output")
    ):
        raise RuntimeError("missing gateway output")
    return answer


def run(job: dict) -> dict:
    with observe(job) as events:
        return session(job, events)


def probe_router(model: str) -> None:
    request = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": "OK"}],
                "max_tokens": 1,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        request, timeout=90
    ) as response:
        answer = json.load(response)
    if answer.get("model") != model or not answer.get("choices"):
        raise RuntimeError(f"router did not serve {model}")


def session(job: dict, events: list[dict]) -> dict:
    try:
        prepared = lifecycle("prepare", job, provider_url=BASE + "/v1")
        for field in (
            "harness",
            "family",
            "endpoint",
            "model",
            "workspace",
            "node",
            "task",
            "temperature",
            "subagents",
        ):
            if prepared[field] != job[field]:
                raise RuntimeError(f"incorrect live binding: {field}")
        if prepared["fresh"] is not True or not prepared["prompt"].strip():
            raise RuntimeError("invalid task state")
        if job.get("probe_router"):
            probe_router(job["model"])
        READY.touch(exist_ok=False)
        deadline = time.monotonic() + 3900
        while not (ROOT / "start").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("barrier not released")
            time.sleep(1)
        start = float((ROOT / "start").read_text())
        delay = start - time.time()
        if delay < -60:
            raise RuntimeError("missed fleet barrier")
        if delay > 0:
            time.sleep(delay)
        events.clear()
        begin = time.time()
        agent_error = None
        answer = None
        signal.alarm(86400)
        try:
            answer = drive(job, prepared["prompt"])
        except Exception as exc:
            agent_error = str(exc)
        finally:
            signal.alarm(0)
        end = time.time()
        requests = list(events)
        if answer is not None:
            if not any(e["status"] == 200 and "first_byte" in e for e in requests):
                raise RuntimeError("no successful live model request recorded")
            grade = lifecycle("grade", job, answer=answer)
            passed = grade["passed"]
            stats = grade["telemetry"]
        else:
            passed = False
            stats = {
                "turns": 0,
                "compactions": 0,
                "llm_seconds": 0.0,
                "queue_seconds": 0.0,
                "tool_seconds": 0.0,
                "host_seconds": 0.0,
                "prefix_hits": 0,
                "prefix_queries": 0,
            }
        stats.update(
            model=job["model"],
            endpoint=job["endpoint"],
            requests=len(requests),
            http_errors=sum(1 for e in requests if e["status"] != 200),
            missed_barrier_seconds=max(0.0, -delay),
        )
        return {
            **job,
            "begin": begin,
            "end": end,
            "passed": passed,
            "agent_error": agent_error,
            "telemetry": stats,
            "requests_log": requests,
        }
    finally:
        if lifecycle("close", job)["clean"] is not True:
            raise RuntimeError("workspace cleanup not verified")


if __name__ == "__main__":

    def terminate(signum: int, frame: object) -> None:
        if signum == signal.SIGALRM:
            raise TimeoutError("agent exceeded 24 hours")
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGALRM, terminate)
    result = run(json.loads(os.environ["ASSIGNMENT"]))
    print("AHARUSH_RESULT " + json.dumps(result, allow_nan=False), flush=True)
