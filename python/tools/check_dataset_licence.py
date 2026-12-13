#!/usr/bin/env python3
"""Refuse training data that is not cleared for commercial use.

The training pipeline is only as commercial-safe as its worst dataset, and the
first version of docs/training/training-pipeline-commercial.md listed WHAM!
as CC BY 4.0 (it is CC BY-NC 4.0) and DEMAND as CC BY 4.0 (it is CC BY-SA
3.0). This script turns the written policy into a check that runs in CI:
dataset_licences.json is the single source of truth, and every entry is
validated against the rules below.

Rules (any failure is an error):

  * the licence must be on the allow list: CC0, CC BY, or proprietary;
  * non-commercial, share-alike, no-derivatives, research-only and unknown
    licences are rejected by name;
  * a dataset whose set licence is permissive but whose clips are not must
    declare `requires_clip_filter` and the per-clip licences it keeps;
  * every allowed dataset needs a source URL and, if attribution is required,
    a citation, because CC BY obligations survive into a shipped product.

The rejected list is checked too: if one of the well-known NC/SA corpora ever
shows up in `datasets`, that is an error regardless of how it is labelled.

Usage:
    python python/tools/check_dataset_licence.py            # check the policy file
    python python/tools/check_dataset_licence.py --list     # everything cleared
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_POLICY = Path(__file__).with_name("dataset_licences.json")

# Licences that permit training on the data and shipping the model, with
# attribution as the only obligation. Compared after normalising to upper case
# and stripping the decorations people add ("CC BY 4.0", "cc-by-4.0", ...).
ALLOWED_PREFIXES = ("CC0", "CC-BY-", "CC BY", "PROPRIETARY")

# Substrings that disqualify a licence outright. Kept explicit so the failure
# message names the reason instead of saying "not allowed".
FORBIDDEN_MARKERS = {
    "NC": "NonCommercial",
    "SA": "ShareAlike",
    "ND": "NoDerivatives",
    "ACADEMIC": "research/academic-only terms",
    "RESEARCH": "research-only terms",
    "UNKNOWN": "unclear provenance",
    "UNLICENSED": "no licence",
}


def normalise(licence: str) -> str:
    return licence.upper().replace("_", "-").strip()


def forbidden_reason(licence: str) -> str | None:
    """Return why a licence is disallowed, or None if it is allowed."""
    norm = normalise(licence)
    for marker, reason in FORBIDDEN_MARKERS.items():
        # NC/SA/ND must match as standalone tokens, so "CC-BY-NC-SA-4.0" hits
        # all three but "ACANTHUS" would not hit "NC".
        tokens = norm.replace("-", " ").replace(".", " ").split()
        if marker in tokens or (
            marker in ("ACADEMIC", "RESEARCH", "UNKNOWN", "UNLICENSED") and marker in norm
        ):
            return reason
    if not any(norm.startswith(p) for p in ALLOWED_PREFIXES):
        return f"'{licence}' is not on the allow list (CC0 / CC BY / proprietary)"
    return None


def check(policy: dict) -> list[str]:
    errors: list[str] = []
    datasets = policy.get("datasets", [])
    rejected = {entry["id"] for entry in policy.get("rejected", [])}

    if not datasets:
        errors.append("no datasets listed; the pipeline would have nothing to train on")

    seen = set()
    for entry in datasets:
        ds = entry.get("id", "<unnamed>")
        if ds in seen:
            errors.append(f"{ds}: listed twice")
        seen.add(ds)

        if ds in rejected:
            errors.append(f"{ds}: listed as both allowed and rejected")

        licence = entry.get("licence", "")
        reason = forbidden_reason(licence)
        if reason:
            errors.append(f"{ds}: {reason} ({licence})")

        if entry.get("share_alike"):
            errors.append(f"{ds}: share_alike is set but ShareAlike licences are excluded")

        if not entry.get("source"):
            errors.append(f"{ds}: no source URL")

        if entry.get("attribution_required") and not entry.get("citation"):
            errors.append(f"{ds}: attribution is required but no citation is recorded")

        per_clip = entry.get("per_clip_licences")
        if per_clip:
            if not entry.get("requires_clip_filter"):
                errors.append(f"{ds}: has per-clip licences but does not set requires_clip_filter")
            for clip_licence in per_clip:
                clip_reason = forbidden_reason(clip_licence)
                if clip_reason:
                    errors.append(f"{ds}: kept clip licence {clip_licence}: {clip_reason}")

    if not rejected:
        errors.append("the rejected list is empty; known NC/SA corpora should be named")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policy", nargs="?", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--list", action="store_true", help="print the cleared datasets")
    args = parser.parse_args()

    if not args.policy.is_file():
        print(f"ERROR: policy file not found: {args.policy}", file=sys.stderr)
        return 1
    policy = json.loads(args.policy.read_text())

    errors = check(policy)
    if errors:
        print("=== LICENCE POLICY ERRORS ===")
        for error in errors:
            print(f"  FAIL {error}")
        return 1

    datasets = policy["datasets"]
    if args.list:
        width = max(len(d["id"]) for d in datasets)
        for entry in datasets:
            filter_note = " (per-clip filter)" if entry.get("requires_clip_filter") else ""
            print(f"  {entry['id']:<{width}}  {entry['licence']}{filter_note}")

    print(f"OK: {len(datasets)} datasets cleared for commercial training")
    print(f"OK: {len(policy['rejected'])} sources excluded by name")
    return 0


if __name__ == "__main__":
    sys.exit(main())
