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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--validator", required=True, type=Path)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--exclude", default=None, help="regex passed to --exclude")
    parser.add_argument("--summary", type=Path, default=None, help="write JSON summary here")
    parser.add_argument("--min-tests", type=int, default=11)
    args = parser.parse_args()

    if not args.validator.is_file():
        print(f"ERROR: validator not found: {args.validator}", file=sys.stderr)
        return 2
    if not args.plugin.is_file():
        print(f"ERROR: plugin not found: {args.plugin}", file=sys.stderr)
        return 2

    version = subprocess.run(
        [str(args.validator), "--version"], capture_output=True, text=True, check=False
    )
    print(f"validator: {args.validator} ({args.validator.stat().st_size} bytes)")
    print(f"version:   {version.stdout.strip() or version.stderr.strip() or '<none>'}")
    if version.returncode != 0:
        print("ERROR: validator --version failed", file=sys.stderr)
        return 2

    listing = subprocess.run(
        [str(args.validator), "list", "tests"], capture_output=True, text=True, check=False
    )
    if listing.returncode != 0:
        print("ERROR: validator list tests failed", file=sys.stderr)
        print(listing.stderr, file=sys.stderr)
        return 2
    all_tests = [ln.strip() for ln in listing.stdout.splitlines() if ln.strip()]
    print(f"discovered: {len(all_tests)} tests")
    if len(all_tests) < args.min_tests:
        print(
            f"ERROR: only {len(all_tests)} tests discovered (< {args.min_tests}); "
            "refusing to report a pass",
            file=sys.stderr,
        )
        return 2

    matched = 0
    selected = all_tests
    if args.exclude:
        pattern = re.compile(args.exclude, re.IGNORECASE)
        selected = [t for t in all_tests if not pattern.search(t)]
        matched = len(all_tests) - len(selected)
    print(f"excluded:   {matched} (filter: {args.exclude!r})")
    print(f"to run:     {len(selected)}")
    if len(selected) < args.min_tests:
        print(
            "ERROR: --exclude leaves too few tests; an over-broad filter would "
            "make this step pass while validating nothing",
            file=sys.stderr,
        )
        return 2

    cmd = [str(args.validator), "validate", str(args.plugin)]
    if args.exclude:
        cmd += ["--exclude", args.exclude]
    print(f"running:    {' '.join(cmd)}", flush=True)
    run = subprocess.run(cmd, capture_output=True, text=True, check=False)
    out = run.stdout + run.stderr
    print(out)

    counts = {name: 0 for name in ("PASSED", "SKIPPED", "WARNING", "FAILED", "CRASHED")}
    for status in STATUS_RE.findall(out):
        counts[status] += 1
    ran = sum(v for k, v in counts.items() if k != "SKIPPED")
    print(f"results:    {counts}")

    summary = {
        "validator": str(args.validator),
        "version": version.stdout.strip(),
        "plugin": str(args.plugin),
        "tests_discovered": len(all_tests),
        "excluded": matched,
        "selected": len(selected),
        "counts": counts,
        "exit_code": run.returncode,
    }
    if args.summary:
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
                f"| {len(all_tests)} | {matched} | {len(selected)} | "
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
