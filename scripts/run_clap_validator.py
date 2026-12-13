#!/usr/bin/env python3
"""Run clap-validator and leave a machine-readable record of what it did.

Why this exists: a bare `clap-validator validate` that runs an empty test set
exits 0, so "the step passed" is not evidence that anything was validated
(and GitHub job logs are not always reachable from tooling). This wrapper:

  1. refuses to run if `list tests` reports nothing;
  2. refuses to run if the --exclude filter leaves almost nothing;
  3. writes a JSON summary (counts per status) and appends a Markdown table to
     $GITHUB_STEP_SUMMARY when that is set;
  4. exits with the validator's exit code.

Usage:
    python3 scripts/run_clap_validator.py \
        --validator build-tools/clap-validator \
        --plugin build/plugins/MambaSuite.clap \
        --exclude 'fuzz|process|param-set-wrong|state-buffered' \
        --summary clap-validator-summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# The human-readable output prints one status word per test. Skipped tests are
# counted separately because the validator skips GUI/editor cases on a headless
# runner and that is expected.
STATUS_RE = re.compile(r"\b(PASSED|SKIPPED|WARNING|FAILED|CRASHED)\b")
# Secondary source of test names, used when `list tests` prints nothing
# parseable (the compiled 0.4.1 release pretty-prints a grouped report rather
# than one name per line). These are the snake_case names from
# src/tests/plugin_instance.rs in the clap-validator source.
NAME_RE = re.compile(r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+){2,})\b")


def _fail(args, stage: str, message: str, **extra: object) -> int:
    """Report a refusal, write the summary anyway, and return exit code 2."""
    print(f"ERROR: {message}", file=sys.stderr)
    print(f"::error title=clap-validator::{stage}: {message}")
    payload = {
        "validator": str(args.validator),
        "plugin": str(args.plugin),
        "stage": stage,
        "error": message,
        **extra,
    }
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(payload, indent=2) + "\n")
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--validator", required=True, type=Path)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--exclude", default=None, help="regex passed to --exclude")
    parser.add_argument("--summary", type=Path, default=None, help="write JSON summary here")
    parser.add_argument("--min-tests", type=int, default=11)
    args = parser.parse_args()

    if not args.validator.is_file():
        return _fail(args, "startup", f"validator not found: {args.validator}")
    if not args.plugin.is_file():
        return _fail(args, "startup", f"plugin not found: {args.plugin}")

    version = subprocess.run(
        [str(args.validator), "--version"], capture_output=True, text=True, check=False
    )

    # A warning annotation is readable through the check-runs API even when the
    # job log and artifacts are not reachable, so the outcome of this script is
    # always inspectable from tooling.
    def notice(msg: str, level: str = "notice") -> None:
        print(f"::{level} title=clap-validator::{msg}")

    print(f"validator: {args.validator} ({args.validator.stat().st_size} bytes)")
    print(f"version:   {version.stdout.strip() or version.stderr.strip() or '<none>'}")
    if version.returncode != 0:
        return _fail(args, "version", "validator --version failed")

    listing = subprocess.run(
        [str(args.validator), "list", "tests"], capture_output=True, text=True, check=False
    )
    if listing.returncode != 0:
        return _fail(args, "list", "validator list tests failed", stderr=listing.stderr)
    # `list tests --json` is the stable interface; fall back to parsing the
    # human-readable report if this build does not support it.
    names: list[str] = []
    as_json = subprocess.run(
        [str(args.validator), "list", "tests", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if as_json.returncode == 0:
        try:
            payload = json.loads(as_json.stdout)
            names = [str(entry.get("name", "")) for entry in payload if entry.get("name")]
        except (json.JSONDecodeError, AttributeError):
            names = []
    if not names:
        names = [ln.strip() for ln in listing.stdout.splitlines() if NAME_RE.fullmatch(ln.strip())]
    print(
        f"discovered: {len(names)} tests (source: {'json' if as_json.returncode == 0 and names else 'text'})"
    )
    if not names:
        return _fail(args, "list", "no parseable test names from list tests")
    notice(f"discovered={len(names)} tests")
    if len(names) < args.min_tests:
        return _fail(
            args,
            "list",
            f"only {len(names)} tests discovered (< {args.min_tests})",
            tests_discovered=len(names),
        )

    matched = 0
    if args.exclude:
        pattern = re.compile(args.exclude, re.IGNORECASE)
        selected = [t for t in names if not pattern.search(t)]
        matched = len(names) - len(selected)
    else:
        selected = names
    print(f"excluded:   {matched} (filter: {args.exclude!r})")
    print(f"to run:     {len(selected)}")
    if len(selected) < args.min_tests:
        return _fail(
            args,
            "filter",
            "--exclude leaves too few tests",
            excluded=matched,
            selected=len(selected),
        )

    cmd = [str(args.validator), "validate", str(args.plugin), "--json"]
    if args.exclude:
        cmd += ["--exclude", args.exclude]
    print(f"running:    {' '.join(cmd)}", flush=True)
    run = subprocess.run(cmd, capture_output=True, text=True, check=False)

    counts = dict.fromkeys(("PASSED", "SKIPPED", "WARNING", "FAILED", "CRASHED"), 0)
    parsed = False
    parse_error = ""
    try:
        # The validator may print progress lines before the JSON document.
        text = run.stdout
        start = min((i for i in (text.find("["), text.find("{")) if i >= 0), default=-1)
        if start < 0:
            raise json.JSONDecodeError("no JSON in stdout", text, 0)
        doc = json.loads(text[start:])
        # 0.4.1 emits {"results": [{"test": ..., "status": {"code": "success",
        # "details": ...}, "duration": {...}}, ...]}. Older builds emitted a bare
        # list with a {"success": ...} / {"skipped": ...} status object; accept
        # both rather than guessing.
        entries = doc.get("results", []) if isinstance(doc, dict) else doc
        mapping = {
            "success": "PASSED",
            "passed": "PASSED",
            "skipped": "SKIPPED",
            "warning": "WARNING",
            "failed": "FAILED",
            "failure": "FAILED",
            "crashed": "CRASHED",
        }
        for entry in entries:
            st = entry.get("status", {}) if isinstance(entry, dict) else {}
            if isinstance(st, dict):
                kind = str(st.get("code") or next(iter(st), "")).lower()
            else:
                kind = str(st).lower()
            counts[mapping.get(kind, "FAILED")] += 1
        parsed = True
        print(json.dumps(payload, indent=2)[:4000])
    except (json.JSONDecodeError, TypeError, AttributeError) as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
        # Older builds may not support --json: fall back to the text statuses.
        out = run.stdout + run.stderr
        print(out)
        for status in STATUS_RE.findall(out):
            counts[status] += 1

    ran = sum(v for k, v in counts.items() if k != "SKIPPED")
    print(f"results:    {counts} (parsed from {'json' if parsed else 'text'})")
    if not parsed:
        print(f"parse note: {parse_error}")
    notice(
        f"stdout-head: {run.stdout.strip()[:300]!r}",
        "notice" if parsed else "warning",
    )
    reported = sum(counts.values())
    if reported < len(selected):
        # Not a failure on its own: the validator can fold equivalent cases
        # together. But it should never be zero on a green run.
        print(
            f"note:       validator reported {reported} results for {len(selected)} selected tests"
        )
    notice(
        f"passed={counts['PASSED']} skipped={counts['SKIPPED']} "
        f"warning={counts['WARNING']} failed={counts['FAILED']} crashed={counts['CRASHED']} "
        f"selected={len(selected)} exit={run.returncode}",
        "warning" if run.returncode != 0 else "notice",
    )

    summary = {
        "validator": str(args.validator),
        "version": version.stdout.strip(),
        "plugin": str(args.plugin),
        "tests_discovered": len(names),
        "excluded": matched,
        "selected": len(selected),
        "counts": counts,
        "parsed": parsed,
        "results_reported": reported,
        "exit_code": run.returncode,
    }
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n")

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with open(gh_summary, "a", encoding="utf-8") as fh:
            fh.write("## clap-validator\n\n")
            fh.write(
                "| tests discovered | excluded | selected | PASSED | SKIPPED | WARNING | FAILED | CRASHED | exit |\n"
            )
            fh.write("|---|---|---|---|---|---|---|---|---|\n")
            fh.write(
                f"| {len(names)} | {matched} | {len(selected)} | "
                f"{counts['PASSED']} | {counts['SKIPPED']} | {counts['WARNING']} | "
                f"{counts['FAILED']} | {counts['CRASHED']} | {run.returncode} |\n"
            )

    if run.returncode != 0:
        print(f"FAIL: validator exited {run.returncode}", file=sys.stderr)
        return run.returncode

    # A clean run must also leave evidence that tests actually executed.
    if ran == 0:
        print("ERROR: validator exited 0 but no test reported a result", file=sys.stderr)
        return 2

    print(f"OK: {counts['PASSED']} passed, {counts['SKIPPED']} skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
