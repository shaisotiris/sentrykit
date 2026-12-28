"""Core data types: an agent trace, the steps in it, and the findings checks produce."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import IntEnum
from typing import Any


class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    @classmethod
    def parse(cls, value: str | int | "Severity") -> "Severity":
        if isinstance(value, Severity):
            return value
        if isinstance(value, int):
            return cls(value)
        return cls[value.strip().upper()]


@dataclass
class Step:
    """One event in an agent run.

    kind is one of: "user", "assistant", "tool_call", "tool_result".
    For tool_call, `tool` and `args` are set. For tool_result, `tool` and `content` are set.
    """

    kind: str
    content: str = ""
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    index: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], index: int = 0) -> "Step":
        return cls(
            kind=d["kind"],
            content=str(d.get("content", "") or ""),
            tool=d.get("tool"),
            args=dict(d.get("args") or {}),
            index=index,
        )


@dataclass
class Trace:
    """A full agent run: the goal it was given and every step it took."""

    goal: str
    steps: list[Step] = field(default_factory=list)
    agent: str = "agent"
    framework: str = "generic"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trace":
        steps = [Step.from_dict(s, i) for i, s in enumerate(d.get("steps", []))]
        return cls(
            goal=d.get("goal", ""),
            steps=steps,
            agent=d.get("agent", "agent"),
            framework=d.get("framework", "generic"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def of_kind(self, *kinds: str) -> list[Step]:
        return [s for s in self.steps if s.kind in kinds]

    @property
    def final_answer(self) -> str:
        answers = self.of_kind("assistant")
        return answers[-1].content if answers else ""


@dataclass
class Finding:
    check: str
    severity: Severity
    message: str
    step: int | None = None
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.name
        return d
