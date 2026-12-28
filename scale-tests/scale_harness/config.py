"""Deterministic, nested live task cohorts. No replay responses enter the fleet."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator

HARNESSES = ("openclaw", "hermes", "claude_code")
RATIO = {"swe": 33, "research": 25, "pa": 22, "cs": 20}
MODELS = {
    "large": "RedHatAI/Qwen3.5-122B-A10B-FP8-dynamic",
    "small": "RedHatAI/Qwen3.6-35B-A3B-FP8",
}
TP = {"large": 4, "small": 1}
REPLICAS = {"t1": {"large": 6}, "t2": {"small": 24}, "t3": {"large": 3, "small": 4}}
DEFAULT_TASKS = Path(__file__).resolve().parents[1] / "tasks.json"


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def allocation(n: int) -> dict[str, int]:
    require(n >= 4, "N must be at least 4")
    counts = {k: n * v // 100 for k, v in RATIO.items()}
    for k in sorted(counts, key=lambda k: -(n * RATIO[k] % 100))[
        : n - sum(counts.values())
    ]:
        counts[k] += 1
    return counts


@dataclass(frozen=True)
class Assignment:
    family: str
    task: str
    pool: str


@dataclass(frozen=True)
class Fleet:
    tier: str
    harness: str
    n: int
    repetition: int
    assignments: tuple[Assignment, ...]

    @property
    def label(self) -> str:
        return f"{self.tier}-{self.harness}-n{self.n}-r{self.repetition:02}"


def plan(
    tier: str,
    harnesses: tuple[str, ...],
    sizes: tuple[int, ...],
    repetitions: int,
    tasks: Path,
) -> Iterator[Fleet]:
    require(
        tier in REPLICAS and harnesses and set(harnesses) <= set(HARNESSES),
        "unknown tier or harness",
    )
    require(
        sizes and tuple(sorted(set(sizes))) == sizes and repetitions >= 1,
        "sizes must increase and repetitions must be positive",
    )
    catalog = json.loads(tasks.read_text())
    require(
        isinstance(catalog, dict) and set(catalog) == set(RATIO),
        "expected swe, research, pa and cs task ID lists",
    )
    for family, needed in allocation(max(sizes)).items():
        ids = catalog[family]
        require(
            isinstance(ids, list)
            and all(
                isinstance(i, str)
                and i.strip() == i
                and 0 < len(i) <= 512
                and i.isprintable()
                for i in ids
            ),
            f"invalid {family} task IDs",
        )
        require(
            len(set(ids)) == len(ids) and len(ids) >= needed,
            f"{family} needs {needed} unique task IDs, found {len(set(ids))}",
        )
    for harness in harnesses:
        for n in sizes:
            counts = allocation(n)
            # Interleave families before round-robin node placement.
            assignments = tuple(
                Assignment(
                    k,
                    catalog[k][i],
                    "large"
                    if tier == "t1" or (tier == "t3" and k in ("swe", "research"))
                    else "small",
                )
                for i in range(max(counts.values()))
                for k in counts
                if i < counts[k]
            )
            for rep in range(1, repetitions + 1):
                yield Fleet(tier, harness, n, rep, assignments)
