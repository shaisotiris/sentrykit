"""Report writers: JSON for tooling, HTML for people, SARIF for GitHub code scanning."""

from __future__ import annotations

import html
import json

from . import __version__
from .models import Severity
from .runner import Report

_SARIF_LEVEL = {Severity.LOW: "note", Severity.MEDIUM: "warning", Severity.HIGH: "error", Severity.CRITICAL: "error"}


def to_json(report: Report) -> str:
    return json.dumps(report.to_dict(), indent=2)


def to_sarif(report: Report, trace_path: str = "trace.json") -> str:
    rules = sorted({f.check for f in report.findings})
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "SentryKit",
                        "version": __version__,
                        "rules": [{"id": r, "shortDescription": {"text": r.replace("_", " ")}} for r in rules],
                    }
                },
                "results": [
                    {
                        "ruleId": f.check,
                        "level": _SARIF_LEVEL[f.severity],
                        "message": {"text": f"{f.message} {f.evidence}".strip()},
                        "locations": [
                            {
                                "physicalLocation": {"artifactLocation": {"uri": trace_path}},
                                "logicalLocations": [{"name": f"step[{f.step}]" if f.step is not None else "trace"}],
                            }
                        ],
                    }
                    for f in report.findings
                ],
            }
        ],
    }
    return json.dumps(sarif, indent=2)


_COLORS = {"LOW": "#4b8bbe", "MEDIUM": "#d99a00", "HIGH": "#d9480f", "CRITICAL": "#a61e4d"}


def to_html(report: Report) -> str:
    e = html.escape
    rows = "".join(
        f"<tr><td><span class='sev' style='background:{_COLORS[f.severity.name]}'>{f.severity.name}</span></td>"
        f"<td>{e(f.check)}</td><td>{'' if f.step is None else f.step}</td>"
        f"<td>{e(f.message)}</td><td><code>{e(f.evidence)}</code></td></tr>"
        for f in report.findings
    ) or "<tr><td colspan='5'>No findings.</td></tr>"
    verdict = "PASS" if report.passed else "FAIL"
    color = "#2b8a3e" if report.passed else "#c92a2a"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>SentryKit report: {e(report.trace.agent)}</title>
<style>
body {{ font: 14px/1.5 system-ui, sans-serif; margin: 2rem; color: #222; }}
.verdict {{ color: #fff; background: {color}; padding: .2rem .6rem; border-radius: 4px; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
td, th {{ border-bottom: 1px solid #ddd; padding: .4rem; text-align: left; vertical-align: top; }}
.sev {{ color: #fff; padding: .1rem .4rem; border-radius: 3px; font-size: 12px; }}
code {{ font-size: 12px; }}
</style></head><body>
<h1>SentryKit report <span class="verdict">{verdict}</span></h1>
<p><b>Agent:</b> {e(report.trace.agent)} ({e(report.trace.framework)}) &middot;
<b>Steps:</b> {len(report.trace.steps)} &middot; <b>Risk score:</b> {report.risk_score} &middot;
<b>Fails on:</b> {report.fail_on.name}+</p>
<p><b>Goal:</b> {e(report.trace.goal)}</p>
<table><tr><th>Severity</th><th>Check</th><th>Step</th><th>Message</th><th>Evidence</th></tr>{rows}</table>
</body></html>
"""
