# Repo review — CLARA (2026-12-11)

Scope: the repository at `main` (2f7b962), plus PR #6 (`docs: add commercial-ready
training pipeline`), which is the one with failed checks. Everything below was run
in this sandbox unless marked *unverified*.

---

## 1. The failed PR

PR #6 has four changed files: a training-pipeline doc, `src/core/MambaLayerRTNeural.h`,
a 12-line CMake block, and five small CI edits. The failing check is
**`build` → `Validate model export (Python round-trip)`**, and it fails for reasons
that predate the PR.

The step runs `python3 python/tools/validate_export.py` with no argument. The script
defaults to `models/model.bin`, but that path is git-ignored: `CMakeLists.txt:277-380`
generates the weights into `<build>/models/model.bin` and deploys them to
`<build>/plugins/models/model.bin`. On a clean tree the step therefore always exits 1.

Reproduced locally on a clean clone of `main`:

```
$ python3 python/tools/validate_export.py
ERROR: models/model.bin not found          # exit 1
$ python3 python/tools/validate_export.py build/models/model.bin
✅ Header valid … VALIDATION PASSED        # exit 0
```

PR #6's own CI edits (commits `9d2e932`…`b13b09b`) are all workarounds for other
broken checks, not the cause of this one: they add `|| true` to the symbol/RPATH
greps and make the model check skip when the file is missing. That hides failures
rather than fixing them — see §2.

**Fix:** branch `arena/a66cb47d-clara`, PR #7. It points the step at the deployed
file, adds a `build/models/` → `build/plugins/models/` fallback inside
`validate_export.py`, and registers the validator as a ctest case so it can no
longer be exercised only by the one step that broke.

---

## 2. What the CI job was really doing

The red step was the visible symptom. The larger problem is that most of the
Linux job could not fail:

| Step | Problem |
|---|---|
| `Verify symbols` | Grepped `build/plugins/MambaSuiteARA.so`. No such target exists — the ARA controller is compiled **into** `MambaSuite.clap` (commit `2f7b962`, issue C13). The greps also had `\|\| true`. It printed nothing and passed on every run. |
| `Verify ARA library` | Same nonexistent `.so`, same `\|\| true`. |
| `Verify stripped` | Only prints a warning; never fails. |
| `Validate CLAP plugin (full)` | `continue-on-error: true` on the only validator run. |
| `Build VST3 wrapper` | Ran, but the uploaded path `build/Release/MambaSuite.vst3` was never verified. Confirmed correct locally for both Ninja and Unix Makefiles, so this one was fine by luck. |
| Windows `Test-Path …` | `Test-Path` returns a boolean; it does not fail the step when the answer is `False`. Both the CLAP and the `MambaSuiteARA.dll` checks pass with nothing built. |
| `ctest` | No `--no-tests=error`: a run that discovers zero tests exits 0. |

PR #7 replaces all of these with checks that exit non-zero: symbols and runpath are
grepped in the `.clap` without a fallback, the Windows checks `throw`, the validator
runs in a separate blocking job, and every `ctest` call uses `--no-tests=error`.

**Resolved during this review — and it was a real finding.** Wrapping the validator
in `scripts/run_clap_validator.py` turned the 1-second "green" into a red job with
an inspectable annotation, which showed the true result:

```
discovered=44 tests
passed=17 skipped=6 warning=0 failed=0 crashed=0 selected=23 exit=0
```

Two things follow:

- the plugin passes every validator test in the required categories (the six
  skips are GUI/editor cases on a headless runner, as `tests/clap_validator.cmake`
  documents);
- the short runtime is legitimate: 17 non-`process()` tests really are that fast.
  The old advisory step just gave no evidence either way.

Getting there required three iterations, each caught by the new gate rather than
by a human reading a green check: an empty test list (exit 2), a status parser that
matched nothing (exit 2), and finally the real 0.4.1 report shape
(`{"results": [{"status": {"code": …}}]}`). Notes for anyone editing it:
`--exclude` is a multiple-use flag, and `list tests --json` is the stable
interface while the human-readable listing is grouped prose.

`actions/upload-artifact@v4` also raised a Node.js 20 deprecation warning on every
run; PR #7 now pins `@v6` (Node 24).

---

## 3. Improvements, in priority order

### P0 — claims that are currently wrong

1. **The VST3 is no longer attached to a GPL/proprietary SDK — but `NOTICE` is the
   only place that says so.** `NOTICE` documents the move to VST3 SDK
   `v3.8.0_build_66` (MIT, 2025-10-20). `README.md:87` says MIT. Both are correct.
   Nothing to change; worth keeping in the release notes when a binary is shipped.

2. **PR #6's dataset table has two licence errors.** This matters because the whole
   point of the document is "100% commercial-safe":
   - **WHAM!** is listed as `CC BY 4.0 / MIT-like`. It is **CC BY-NC 4.0** and
     explicitly non-commercial ([wham.whisper.ai](http://wham.whisper.ai/)).
   - **DEMAND** is listed as `CC BY 4.0 / MIT-like`. The published terms are
     **CC BY-SA 3.0** ([Zenodo 1227121](https://zenodo.org/records/1227121)).
     The Zenodo metadata now says CC BY 4.0, but the dataset document says SA 3.0,
     and a ShareAlike term is exactly what the document claims to avoid.
   - **FSD50K** is listed as CC BY 4.0 / CC0. The *dataset* is CC BY, but every
     clip carries its own Freesound licence: 6,041 clips are **CC BY-NC** and 1,777
     are **CC Sampling+**. The "(filtered)" note is right; make it a hard rule with
     a per-clip check, not a parenthetical. ([Zenodo 4060432](https://zenodo.org/records/4060432))
   - Slakh2100 is 44.1 kHz, not 48 kHz — fine, but the table's "Native SR" column
     is used to justify resampling, so it should be right.

   **RESOLVED.** The document now has two tables: *cleared* (VCTK, Common Voice,
   LibriTTS-R, Slakh2100, MUSAN, FSD50K-after-filter, proprietary) and *excluded
   with the reason*. MUSAN replaces WHAM!/DEMAND as the noise source — it is
   CC BY 4.0 and the corpus paper states only commercial-use material was
   included, so it is a real substitute rather than a gap. FSD50K's clip filter is
   a rule, not a note.

   Because a paragraph in a document is not a control, the table is now enforced:
   - `python/tools/dataset_licences.json` is the policy in machine-readable form;
   - `python/tools/check_dataset_licence.py` fails on NC/SA/ND/research-only or
     unlisted licences, on CC BY without a recorded citation, on a per-clip corpus
     without a declared filter, and on any id that also appears in the rejected
     list (so WHAM! cannot be re-added by relabelling it);
   - `python/tools/test_check_dataset_licence.py` has 11 tests, one per rule;
   - the CI `lint` job runs the checker, and `test_check_dataset_licence` +
     `test_dataset_policy` are ctest targets, so `ctest` covers it locally.

3. **`models/ref_meta.txt` says `sample_rate=44100` while the pipeline is moving to
   48 kHz.** The fixtures are a 440 Hz sine so nothing breaks, but the file is the
   provenance record for the C++ tests. Either label it "sample rate the reference
   was written at (informational)" or move it to 48 kHz with the fixtures.

   **Not changed, deliberately.** `ref_meta.txt` is a generated artefact
   (`python/tools/dump_engine_reference.py:236`) whose sha256 is asserted in CI and
   in `models/README.md`. Editing the field without regenerating the reference would
   make the provenance record disagree with the fixtures it describes. The clean fix
   is to regenerate both at 48 kHz, which changes the reference sha256 and every
   fixture that cites it — a separate change from a documentation merge. Tracked in
   §5.

### P1 — the measurement that is supposed to protect P1

4. **`test_perf_budget` passes because it is loose, not because the engine is fast.**
   Measured here (Debug, GCC 12, the same configuration the CI `test` job uses):
   `ratio 0.575–0.609` against a budget of `3.0`, and `5.5 ms/sample` —
   **26,433 % of one core per 48 kHz mono stream, 0.004× real time.** The test's own
   comment says it should be `~0.8–1.0`, and `docs/TODO.md` P1.5 already records that
   the budget needs re-basing after `-ffast-math` was removed. Two problems:
   - the relative budget (`3.0`) is ~5× the real value, so a 5× regression passes;
   - the absolute ceiling (`15 ms/sample`) is ~3× the current cost.
   Recommendation: set the relative budget from a median of a few CI runs (start at
   1.0) and cut the absolute ceiling to ~2 ms/sample for the Development config.
   Keep the per-stream percentages in the output; they are the honest number
   (`docs/TODO.md` P1 says "roughly 20x" — the measured figure is ~529× for stereo).

5. **The reference fixtures and the performance test don't run at 48 kHz.** The
   engine has no resampler and no sample-rate-dependent state, so a DAW running at
   44.1 kHz or 96 kHz gets the same coefficients with a different real-time meaning
   (tail length is scaled by `sample_rate`, but `dt`/`A` are not). Decide and
   document: either the plugin is 48 kHz-only (and reports it), or the training
   pipeline's "48 kHz end-to-end" claim needs a rate-conditioning story.

### P2 — correctness in the engine

6. **`normalize_if_needed` is an audible gain step** (README §Engine). It rescales
   the state every 4096 samples when `max|ssm_real| > 1`. The right fix is a bound
   on `A_bar` at training time, not a runtime clamp; a clamp also makes the
   float32-vs-float64 drift test (2.0 % of peak in 12 ms) hard to interpret.

7. **`A_bar = (1+aΔ/2)/(1−aΔ/2)` goes negative for `aΔ < −2`.** Nothing clamps it,
   and the decay term it feeds is sign-sensitive. Add an assertion in
   `step_dt_A()` (Debug only) and a unit test that drives `dt` to the boundary.

8. **`MambaLayerRTNeural.h` (PR #6) does not match the engine it claims to
   replace.** Three concrete mismatches, all visible without running it:
   - `A_t[h] = -softplus(dd_A[h])` in `SsmBlock.cpp:251`; the header uses
     `-exp(log_A_real_)` — a different parametrisation of the same state.
   - `D_` is applied per channel (`D_[c]`), i.e. per *element of the head dim*, not
     per head as in the engine (`D_proj[h]`, `SsmBlock.cpp:412-419`), and the MIMO
     `mimo_x/mimo_z/mimo_o` rank-4 terms are absent entirely.
   - The header has no test and is not referenced by any target (`CLARA_USE_RTNEURAL`
     defaults OFF and nothing `#include`s it). Shipping it as "matches PyTorch within
     1e-5" in the doc is a claim with no evidence. Either add a test that runs both
     implementations on the same weights, or move it to a design doc.

   Separately: **ADR-001 already rejected RTNeural** ("supports MLP/RNN/GRU/LSTM
   only. No S6 selective scan model", `ADR-001-shared-onnx-inference-engine.md:37`),
   which is exactly why the header is hand-written rather than generated from
   RTNeural layers. PR #6's title says "zero-alloc MambaLayerRTNeural" but nothing
   in it uses RTNeural; the dependency is downloaded and never linked. PR #7 deletes
   that block.

### P2 — repository hygiene

9. **`.gitignore` has duplicate blocks** (`.agent_context/`, `AGENTS.md`, `CLAUDE.md`,
   `SESSION_LOG.md`, `omo-config.json` appear twice). Harmless, but it is the file
   that hid the `model.bin` problem for a month — worth keeping tidy.

   **RESOLVED.** The second block (lines 73–77) is removed. The five rules now
   appear once, and `git check-ignore` confirms `models/model.bin`, `AGENTS.md`
   and `SESSION_LOG.md` are still ignored.

10. **`.gitattributes` and `.gitignore` disagree about `model.bin`.** `.gitattributes`
    says "Model weights are committed directly to the repository", `.gitignore` line
    70 ignores `models/model.bin`. The `.gitignore` version is the current truth (weights
    are generated). Update the `.gitattributes` comment so the next person doesn't
    commit weights by accident.

    **RESOLVED.** The header now says weights are not committed and not in LFS, names
    the generator (`export_mamba_weights.py --seed 42`) and `models/ref_meta.txt`, and
    explains why the `-text -diff` rule is kept anyway. Verified with
    `git check-ignore -v models/model.bin` (`.gitignore:70`) and `git ls-files models/`
    (only the reference fixtures are tracked).

11. **`docs/` mixes current and historical ADRs.** ADR-001/009/010 are marked
    HISTORICAL, ADR-004/006 carry inline update notes, and `ADR-009.md`/`ADR-010.md`
    are bare numbers while the rest have descriptive names. A `docs/adr/README.md`
    index with one line per ADR (status, superseded-by) would make the older ONNX-era
    documents clearly historical instead of looking like current design.

12. **Training docs contradict each other about licences.** `docs/training/TRAINING.md`,
    `QUICKSTART.md` and `PER_TRACK_PROCESSOR.md` all use **MUSDB18-HQ** (CC BY-NC-SA),
    while PR #6's new document says MUSDB was "strictly excluded". Both cannot be the
    dataset story. Pick one and make the others link to it.

    **RESOLVED by making the split explicit rather than deleting either side.** The
    three MUSDB18-HQ guides keep their instructions (they are how the existing
    research runs reproduce) but now open with a `licence-status: non-commercial`
    marker and a warning banner that names the licence, says the result cannot ship,
    and links to the commercial pipeline. `README.md` says the same in one line. A
    future CI check can fail the build if a commercial config ever points at one of
    the marked files.

13. **No `permissions:` and no `concurrency:` in the workflow.** The workflow only needs
   `contents: read`; the default token is broader. And with six jobs per push, a
   `concurrency: group: ci-${{ github.ref }}, cancel-in-progress: true` block saves
   runner minutes on force-pushes.

    **RESOLVED.** `permissions: contents: read` is set at workflow level.
    Concurrency cancels superseded runs on `pull_request` only — `cancel-in-progress`
    is deliberately false on `main`, so a push to main always gets a complete
    green/red result rather than being cancelled by the next push.

14. **Actions are pinned to tags, not SHAs.** For a public repo this is acceptable;
    if the build is ever released, pin `actions/checkout`, `setup-python` and
    `upload-artifact` to commit SHAs. Dependabot can do this automatically
    (`versioning-strategy: increase`).

15. **`python/tools/test_model.py` and the `scripts/*.sh` launchers are ROCm-specific
    and not exercised by CI.** At minimum, add them to the `lint` job's ruff/black
    targets (already done in PR #7 for `scripts/`), and consider a one-line
    `python -m compileall` in the lint job so import-time syntax errors surface.

### P3 — supply chain

16. **Two FetchContent dependencies track a mutable ref:** `ara_sdk` at
    `releases/2.3.0` and `clap-wrapper` at `v0.14.0` are tags, and the VST3 SDK at
    `v3.8.0_build_66`. Tags can be moved. Pin to commit SHAs the way CLAP already is
    (`29ffcc27…`). This is cheap and makes the dependency table in `README.md`
    reproducible.

17. **No SBOM or licence scan in CI.** `NOTICE` is carefully maintained by hand;
    `cargo-about`/`reuse`/`licensecheck` would catch a new dependency that needs a
    NOTICE entry before it ships.

---

## 4. What I verified locally

| Check | Result |
|---|---|
| Clean-tree `validate_export.py` (old default path) | exit 1 — reproduces the red step |
| Same with `build/models/model.bin` | exit 0 |
| `model.bin` regeneration + sha256 vs `ref_meta.txt` | match (`bc10f763…`) |
| `cmake` + build + `ctest` (Debug, GCC 12, Ninja) | 7/7 pass |
| VST3 artefact path, Ninja **and** Unix Makefiles | `build/Release/MambaSuite.vst3` in both |
| `clap_entry` / `ARAGetFactory` in `MambaSuite.clap` | both present, `RUNPATH=$ORIGIN` |
| `pre-commit run --all-files` (after PR #7's formatting fixes) | all hooks pass |
| `test_perf_budget` | `0.575–0.609` ratio vs budget `3.0`; 5.5 ms/sample |

CI caveat: this sandbox cannot reach `release-assets.githubusercontent.com`, so the
clap-validator download was exercised on the runner (the `build` job's advisory step
completed in under a second — see §2, last paragraph) but its output could not be
read from here.
