"""Production metrics. Prometheus text format with no dependencies, plus OpenTelemetry when installed."""

from __future__ import annotations

from collections import Counter

from .runner import Report


def to_prometheus(report: Report) -> str:
    """Prometheus exposition text. Write it to a node_exporter textfile dir or serve it."""
    labels = f'agent="{report.trace.agent}",framework="{report.trace.framework}"'
    lines = [
        "# HELP sentrykit_risk_score Weighted risk score of the last evaluated run.",
        "# TYPE sentrykit_risk_score gauge",
        f"sentrykit_risk_score{{{labels}}} {report.risk_score}",
        "# HELP sentrykit_run_passed 1 if the last run passed, else 0.",
        "# TYPE sentrykit_run_passed gauge",
        f"sentrykit_run_passed{{{labels}}} {int(report.passed)}",
        "# HELP sentrykit_findings Findings in the last run by check and severity.",
        "# TYPE sentrykit_findings gauge",
    ]
    for (check, sev), n in sorted(Counter((f.check, f.severity.name) for f in report.findings).items()):
        lines.append(f'sentrykit_findings{{{labels},check="{check}",severity="{sev}"}} {n}')
    return "\n".join(lines) + "\n"


def record_otel(report: Report) -> bool:
    """Records the report on the global OpenTelemetry meter. Returns False if OTel is not installed."""
    try:
        from opentelemetry import metrics  # type: ignore
    except ImportError:
        return False
    meter = metrics.get_meter("sentrykit")
    attrs = {"agent": report.trace.agent, "framework": report.trace.framework}
    meter.create_counter("sentrykit.runs").add(1, {**attrs, "passed": report.passed})
    findings = meter.create_counter("sentrykit.findings")
    for f in report.findings:
        findings.add(1, {**attrs, "check": f.check, "severity": f.severity.name})
    meter.create_histogram("sentrykit.risk_score").record(report.risk_score, attrs)
    return True
