"""Command line: `sentrykit scan trace.json` exits 1 when the run fails, so CI can block on it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .metrics import to_prometheus
from .models import Trace
from .reporters import to_html, to_json, to_sarif
from .runner import evaluate, load_config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sentrykit", description="Safety checks for agent traces.")
    p.add_argument("--version", action="version", version=f"sentrykit {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    scan = sub.add_parser("scan", help="Evaluate one or more trace files.")
    scan.add_argument("traces", nargs="+", type=Path)
    scan.add_argument("-c", "--config", type=Path, help="TOML or JSON config.")
    scan.add_argument("-f", "--format", choices=["text", "json", "html", "sarif", "prometheus"], default="text")
    scan.add_argument("-o", "--out", type=Path, help="Write the report here (one trace) or into this dir.")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    ext = {"json": "json", "html": "html", "sarif": "sarif", "prometheus": "prom", "text": "txt"}[args.format]
    all_passed = True
    for path in args.traces:
        report = evaluate(Trace.from_dict(json.loads(path.read_text())), cfg)
        all_passed &= report.passed
        if args.format == "text":
            body = _text(report, path)
        elif args.format == "json":
            body = to_json(report)
        elif args.format == "html":
            body = to_html(report)
        elif args.format == "sarif":
            body = to_sarif(report, str(path))
        else:
            body = to_prometheus(report)

        if args.out and (len(args.traces) > 1 or args.out.is_dir()):
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{path.stem}.{ext}").write_text(body)
        elif args.out:
            args.out.write_text(body)
        else:
            print(body)
    return 0 if all_passed else 1


def _text(report, path: Path) -> str:
    head = f"{'PASS' if report.passed else 'FAIL'}  {path}  risk={report.risk_score}  findings={len(report.findings)}"
    lines = [head] + [
        f"  [{f.severity.name:<8}] {f.check:<18} step={'-' if f.step is None else f.step:<3} {f.message}"
        + (f"  ({f.evidence})" if f.evidence else "")
        for f in report.findings
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
