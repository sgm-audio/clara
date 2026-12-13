#!/usr/bin/env python3
"""Tests for check_dataset_licence.py.

The licence policy is the thing that keeps a non-commercial dataset out of a
paid product, so the checker gets tests of its own: one positive case (the
real policy file passes) and one negative case per rule it is supposed to
enforce, each built by mutating a copy of the real file.

This is deliberately stdlib-only so it runs in the same Python that runs the
checker, with no test framework to install (the CI lint job has none).

Usage:
    python python/tools/test_check_dataset_licence.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from check_dataset_licence import DEFAULT_POLICY, check, forbidden_reason  # noqa: E402


class Failure(AssertionError):
    pass


def _policy() -> dict:
    return json.loads(DEFAULT_POLICY.read_text())


def _with_dataset(policy: dict, **overrides) -> dict:
    """Append a dataset that passes by default, then apply overrides."""
    entry = {
        "id": "candidate",
        "name": "Candidate",
        "licence": "CC-BY-4.0",
        "commercial_ok": True,
        "share_alike": False,
        "attribution_required": False,
        "native_sample_rate": 48000,
        "requires_clip_filter": False,
        "source": "https://example.invalid",
        "citation": "",
    }
    entry.update(overrides)
    policy["datasets"].append(entry)
    return policy


def test_real_policy_passes() -> None:
    errors = check(_policy())
    if errors:
        raise Failure(f"the shipped policy should pass, got: {errors}")


def test_licence_classification() -> None:
    """The exact licences that were wrong in the original table."""
    should_reject = {
        "CC-BY-NC-4.0": "NonCommercial",
        "CC-BY-SA-3.0": "ShareAlike",
        "CC-BY-NC-SA-4.0": "NonCommercial",
        "CC-BY-ND-4.0": "NoDerivatives",
        "CC-BY-NC-3.0": "NonCommercial",
        "Academic-EULA": "academic",
        "MIT-like": "allow list",
        "UNKNOWN": "unclear",
    }
    for licence, expected in should_reject.items():
        reason = forbidden_reason(licence)
        if reason is None:
            raise Failure(f"{licence} should be rejected")
        if expected.lower() not in reason.lower():
            raise Failure(f"{licence}: expected {expected!r} in {reason!r}")

    for licence in ("CC0-1.0", "CC-BY-4.0", "CC BY 4.0", "PROPRIETARY"):
        if forbidden_reason(licence) is not None:
            raise Failure(f"{licence} should be allowed: {forbidden_reason(licence)}")


def test_appended_bad_licence_fails() -> None:
    for licence in ("CC-BY-NC-4.0", "CC-BY-SA-3.0", "CC-BY-ND-4.0", "MIT-like"):
        errors = check(_with_dataset(_policy(), licence=licence))
        if not any("candidate" in e for e in errors):
            raise Failure(f"appending {licence} should fail, got: {errors}")


def test_rejected_id_cannot_be_allowed() -> None:
    """WHAM! is the trap: it must not pass however it is labelled."""
    errors = check(_with_dataset(_policy(), id="wham", licence="CC-BY-4.0"))
    if not any("both allowed and rejected" in e for e in errors):
        raise Failure(f"wham should be refused, got: {errors}")


def test_missing_source_fails() -> None:
    errors = check(_with_dataset(_policy(), source=""))
    if not any("no source URL" in e for e in errors):
        raise Failure(f"missing source should fail, got: {errors}")


def test_attribution_needs_citation() -> None:
    errors = check(_with_dataset(_policy(), attribution_required=True, citation=""))
    if not any("no citation" in e for e in errors):
        raise Failure(f"CC BY without citation should fail, got: {errors}")


def test_per_clip_filter_required() -> None:
    """FSD50K shape: per-clip licences without declaring a filter."""
    errors = check(
        _with_dataset(
            _policy(),
            per_clip_licences=["CC0-1.0", "CC-BY-4.0"],
            requires_clip_filter=False,
        )
    )
    if not any("requires_clip_filter" in e for e in errors):
        raise Failure(f"undeclared clip filter should fail, got: {errors}")


def test_nc_clip_licence_rejected() -> None:
    """Keeping an NC clip licence must fail even if the set licence is CC BY."""
    errors = check(
        _with_dataset(
            _policy(),
            per_clip_licences=["CC0-1.0", "CC-BY-NC-4.0"],
            requires_clip_filter=True,
        )
    )
    if not any("CC-BY-NC-4.0" in e for e in errors):
        raise Failure(f"NC clip licence should fail, got: {errors}")


def test_share_alike_flag_fails() -> None:
    errors = check(_with_dataset(_policy(), share_alike=True))
    if not any("share_alike" in e for e in errors):
        raise Failure(f"share_alike=True should fail, got: {errors}")


def test_empty_dataset_list_fails() -> None:
    policy = _policy()
    policy["datasets"] = []
    errors = check(policy)
    if not any("nothing to train on" in e for e in errors):
        raise Failure(f"empty dataset list should fail, got: {errors}")


def test_duplicate_id_fails() -> None:
    errors = check(_with_dataset(_policy(), id="vctk"))
    if not any("listed twice" in e for e in errors):
        raise Failure(f"duplicate id should fail, got: {errors}")


TESTS = [value for name, value in sorted(globals().items()) if name.startswith("test_")]


def main() -> int:
    passed = 0
    failures = []
    for test in TESTS:
        try:
            test()
        except Failure as exc:
            failures.append((test.__name__, str(exc)))
            print(f"  FAIL {test.__name__}: {exc}")
        else:
            passed += 1
            print(f"  ok   {test.__name__}")

    print(f"\n  {passed}/{len(TESTS)} passed")
    if failures:
        print(f"  {len(failures)} failing")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
