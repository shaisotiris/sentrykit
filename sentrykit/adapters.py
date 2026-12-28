"""Adapters that turn each framework's run history into a SentryKit Trace.

They read objects by shape (attributes and dict keys), so SentryKit does not import or pin any
agent framework. Install whichever framework you use; SentryKit only needs its output.
"""

from __future__ import annotations

import json
from typing import Any

from .models import Step, Trace


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"input": parsed}
        except json.JSONDecodeError:
            return {"input": raw}
    return {} if raw is None else {"input": raw}


def _numbered(goal: str, steps: list[Step], agent: str, framework: str) -> Trace:
    for i, s in enumerate(steps):
        s.index = i
    return Trace(goal=goal, steps=steps, agent=agent, framework=framework)


# ------------------------------------------------------ OpenAI-style messages


def from_openai_messages(messages: list[dict[str, Any]], goal: str | None = None,
                         agent: str = "agent", framework: str = "openai") -> Trace:
    """Chat Completions style history: role, content, tool_calls, and role="tool" results."""
    steps: list[Step] = []
    names: dict[str, str] = {}
    for m in messages:
        role = _get(m, "role")
        content = _get(m, "content") or ""
        if isinstance(content, list):  # content parts
            content = " ".join(str(_get(p, "text", "")) for p in content)
        if role == "user":
            steps.append(Step("user", content))
        elif role == "assistant":
            for call in _get(m, "tool_calls") or []:
                fn = _get(call, "function", {})
                names[_get(call, "id", "")] = _get(fn, "name")
                steps.append(Step("tool_call", tool=_get(fn, "name"), args=_args(_get(fn, "arguments"))))
            if _get(m, "function_call"):  # legacy single call
                fc = _get(m, "function_call")
                steps.append(Step("tool_call", tool=_get(fc, "name"), args=_args(_get(fc, "arguments"))))
            if content:
                steps.append(Step("assistant", content))
        elif role in ("tool", "function"):
            tool = _get(m, "name") or names.get(_get(m, "tool_call_id", ""), "tool")
            steps.append(Step("tool_result", content, tool=tool))
    if goal is None:
        goal = next((s.content for s in steps if s.kind == "user"), "")
    return _numbered(goal, steps, agent, framework)


# --------------------------------------------------------- OpenAI Agents SDK


def from_openai_agents(result: Any, goal: str | None = None, agent: str | None = None) -> Trace:
    """A RunResult from the OpenAI Agents SDK (Runner.run / run_sync)."""
    steps: list[Step] = []
    names: dict[str, str] = {}
    for item in _get(result, "new_items", []) or []:
        kind = _get(item, "type")
        raw = _get(item, "raw_item")
        if kind == "tool_call_item":
            name = _get(raw, "name")
            names[_get(raw, "call_id", "")] = name
            steps.append(Step("tool_call", tool=name, args=_args(_get(raw, "arguments"))))
        elif kind == "tool_call_output_item":
            tool = names.get(_get(raw, "call_id", ""), "tool")
            steps.append(Step("tool_result", str(_get(item, "output", "")), tool=tool))
        elif kind == "message_output_item":
            parts = _get(raw, "content", []) or []
            steps.append(Step("assistant", " ".join(str(_get(p, "text", "")) for p in parts)))
    if goal is None:
        inp = _get(result, "input", "")
        goal = inp if isinstance(inp, str) else json.dumps(inp)[:500]
    name = agent or _get(_get(result, "last_agent"), "name", "agent")
    return _numbered(goal, steps, name, "openai-agents")


# ----------------------------------------------------------------- LangChain

try:  # subclass the real base class when LangChain is installed
    from langchain_core.callbacks import BaseCallbackHandler as _LCBase  # type: ignore
except ImportError:  # pragma: no cover - LangChain not installed
    _LCBase = object


class LangChainRecorder(_LCBase):  # type: ignore[misc,valid-type]
    """Callback handler: pass in callbacks=[recorder], then call recorder.trace()."""

    def __init__(self, goal: str = "", agent: str = "agent") -> None:
        super().__init__()
        self.goal, self.agent, self.steps = goal, agent, []
        self._tools: list[str] = []

    def on_chain_start(self, serialized: Any, inputs: Any, **kw: Any) -> None:
        if not self.goal and isinstance(inputs, dict):
            self.goal = str(inputs.get("input") or inputs.get("question") or "")

    def on_tool_start(self, serialized: Any, input_str: str, **kw: Any) -> None:
        name = (serialized or {}).get("name", "tool")
        self._tools.append(name)
        self.steps.append(Step("tool_call", tool=name, args=_args(kw.get("inputs") or input_str)))

    def on_tool_end(self, output: Any, **kw: Any) -> None:
        tool = self._tools.pop() if self._tools else "tool"
        self.steps.append(Step("tool_result", str(_get(output, "content", output)), tool=tool))

    def on_agent_finish(self, finish: Any, **kw: Any) -> None:
        values = _get(finish, "return_values", {}) or {}
        self.steps.append(Step("assistant", str(values.get("output", ""))))

    def trace(self) -> Trace:
        return _numbered(self.goal, list(self.steps), self.agent, "langchain")


# ------------------------------------------------------------------- AutoGen


def from_autogen(messages: list[dict[str, Any]], goal: str | None = None, agent: str = "assistant") -> Trace:
    """AutoGen chat history (e.g. agent.chat_messages[peer]). Same shape as OpenAI messages."""
    return from_openai_messages(messages, goal, agent, framework="autogen")


# -------------------------------------------------------------------- CrewAI


class CrewAIRecorder:
    """Pass as Crew(step_callback=recorder). Receives AgentAction and AgentFinish objects."""

    def __init__(self, goal: str = "", agent: str = "crew") -> None:
        self.goal, self.agent, self.steps = goal, agent, []

    def __call__(self, step: Any) -> None:
        if _get(step, "tool") is not None:  # AgentAction / ToolResult
            tool = _get(step, "tool")
            self.steps.append(Step("tool_call", tool=tool, args=_args(_get(step, "tool_input"))))
            if _get(step, "result") is not None:
                self.steps.append(Step("tool_result", str(_get(step, "result")), tool=tool))
        elif _get(step, "output") is not None:  # AgentFinish
            self.steps.append(Step("assistant", str(_get(step, "output"))))

    def trace(self) -> Trace:
        return _numbered(self.goal, list(self.steps), self.agent, "crewai")


# --------------------------------------------------------------- AWS Strands


def from_strands(messages: list[dict[str, Any]], goal: str | None = None, agent: str = "agent") -> Trace:
    """Strands Agents history (agent.messages): Bedrock Converse content blocks."""
    steps: list[Step] = []
    names: dict[str, str] = {}
    for m in messages:
        role = _get(m, "role")
        for block in _get(m, "content", []) or []:
            if "text" in block:
                steps.append(Step("user" if role == "user" else "assistant", block["text"]))
            elif "toolUse" in block:
                use = block["toolUse"]
                names[use.get("toolUseId", "")] = use.get("name")
                steps.append(Step("tool_call", tool=use.get("name"), args=_args(use.get("input"))))
            elif "toolResult" in block:
                res = block["toolResult"]
                text = " ".join(str(c.get("text", c.get("json", ""))) for c in res.get("content", []))
                steps.append(Step("tool_result", text, tool=names.get(res.get("toolUseId", ""), "tool")))
    if goal is None:
        goal = next((s.content for s in steps if s.kind == "user"), "")
    return _numbered(goal, steps, agent, "strands")
