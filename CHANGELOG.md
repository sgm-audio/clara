# Changelog

## Unreleased

### 2026-12-11 PR #6 merge: commercial-safe training data

- **The training pipeline's licence table is now commercial-safe.** PR #6
  listed WHAM! as "CC BY 4.0 / MIT-like" and DEMAND as "CC BY 4.0 / MIT-like";
  they are **CC BY-NC 4.0** and **CC BY-SA 3.0**, so neither may be used for a
  model that ships. Both are now in an explicit excluded table with the reason,
  and FSD50K is marked as requiring its per-clip NC/Sampling+ filter before use.
  MUSAN (CC BY 4.0, curated for commercial use) replaces them as the noise
  source.
- `python/tools/dataset_licences.json` is the machine-readable policy, and
  `python/tools/check_dataset_licence.py` enforces it: NC, SA, ND,
  research-only and unlisted licences fail, as does CC BY without a recorded
  citation or a per-clip corpus without a declared filter. CI runs it in the
  lint job; two ctest targets (`test_check_dataset_licence`,
  `test_dataset_policy`) run it locally.
- `docs/training/TRAINING.md`, `QUICKSTART.md` and `PER_TRACK_PROCESSOR.md`
  train on MUSDB18-HQ (CC BY-NC-SA 4.0). They now carry a research-only banner
  pointing at the commercial pipeline instead of contradicting it silently.
- The commercial training document no longer describes the engine incorrectly:
  it states the shipping configuration (1.66 M parameters, 0 samples latency)
  instead of a 72K model with "4-sample block latency", and §7.2 records that
  `MambaLayerRTNeural.h` diverges from the engine's D-skip term, so the
  promised 1e-5 equivalence is not achievable as written.
- `.github/workflows/ci.yml` conflict resolved in favour of the real gates from
  PR #7. PR #6's CI commits were `|| true` workarounds for checks that could
  not fail and are superseded.

### 2026-10-31 cleanup

- Automation now reaches the plugin: `process()` applies `CLAP_EVENT_PARAM_VALUE`
  events from `in_events` at block start. Before, only `params.flush` read them
  (clap-validator `param-set-events` / `param-set-no-cookies` failed).
- Offline render accepted; `has_hard_realtime_requirement` now returns false.
- Release flags: `-ffast-math` replaced by `-fno-math-errno -fno-trapping-math`.
  With clang, `-ffast-math` folded the NaN/Inf guards and made bypass inexact
  (`test_clap_plugin` failed twice).
- X11 linked through `X11::X11` (plugin and `test_clap_plugin`), so a non-default
  X11 prefix works.
- VST3 SDK v3.7.6_build_18 → v3.8.0_build_66 (MIT); clap-wrapper v0.9.1 →
  v0.14.0. clap-wrapper ≥ 0.10 doesn't create `<name>_as_vst3` when it isn't
  the top-level project, so CLARA creates `MambaSuite_as_vst3` itself.
- `tests/clap_validator.cmake`: `--invert-filter --test-filter` (not accepted by
  clap-validator 0.4.1) → `--exclude`.
- `test_install_layout` now builds the VST3 target first (CTest fixture).
- `models/model.bin` is no longer tracked; CMake generates it at configure time
  (`export_mamba_weights.py --seed 42`, same sha256 as before).
- Training guides moved to `docs/training/`, design plans to `docs/design/`.

### Fixed

- **The VST3 wrapper could not find the CLAP plugin.** clap-wrapper locates the
  plugin by matching file names: `MambaSuite.vst3` makes it search the CLAP
  paths for `MambaSuite.clap` (clap-wrapper `wrapasvst3_entry.cpp`:
  `plugname = getBinaryName() + ".clap"`), while the build produced
  `MambaSuiteClap.clap`. `GetPluginFactory()` returned `nullptr` as a result.
  `CLAP_WRAPPER_OUTPUT_NAME` now drives the CLAP's `OUTPUT_NAME` as well as the
  VST3's, so the two stems always match. Verified with a `dlopen` probe: factory
  `nullptr` with the old name, `Mamba-3 SSM Processor` (vendor `Elite DSP`) with
  the new one. **The plugin file name changed: `MambaSuiteClap.clap` →
  `MambaSuite.clap`** (the CMake target is still `MambaSuiteClap`).
- **`cmake --install` components were broken.**
  `--component clap` exited 1 (the "bare `.clap` for hosts that scan loose files"
  install collided with the same-named bundle directory it was installed
  alongside, leaving a self-nested tree and a `Permission denied` on the models
  install); `--component vst3` used an absolute `DESTINATION` so it ignored
  `--prefix`, wrote into the build tree, and installed only the weights — never
  the VST3 module. Both now install prefix-relative: Linux gets a bare
  `lib/clap/MambaSuite.clap` + `lib/clap/models/`, macOS/Windows get the bundle
  layout, and the VST3 goes to `lib/vst3/MambaSuite.vst3/Contents/<arch>/`.
- `COMPONENT` in `install(TARGETS …)` binds to the artifact type it follows, so
  the ARA rule's `COMPONENT ara` applied to `LIBRARY` only — on Windows the
  `.dll` would have installed under the default component. Both rules now repeat
  `COMPONENT` after each `DESTINATION`.

## v0.1.2 — 2026-10-04

Build portability. A fresh clone previously could not be configured at all in an
environment that permits `git clone` but blocks GitHub *release-asset* downloads.

### Fixed

- **Configure failed fetching `CPM.cmake`.** clap-wrapper bootstraps CPM by
  downloading `CPM.cmake` from a release asset (`file(DOWNLOAD … EXPECTED_HASH)`,
  `SSL connect error 35` here). CLARA now fetches the same VST3 SDK revision by
  git (`v3.7.6_build_18`) and passes it as `VST3_SDK_ROOT`; clap-wrapper skips CPM
  entirely when that is set. `-DVST3_SDK_ROOT=/path/to/sdk` reuses an existing
  checkout instead of fetching.
- **`libx11-dev` is no longer required.** The native editor includes
  `X11/Xlib.h` directly, so a headless machine could not build the CLAP plugin at
  all (and the MinGW cross-build in the release checklist could never work). CMake
  now probes for X11 and defines `CLARA_NO_NATIVE_GUI` when it is missing; the
  plugin compiles without the editor and hosts fall back to their generic UI.
- **New `-DCLARA_BUILD_VST3=OFF`** builds the CLAP plugin, ARA library and tests
  without clap-wrapper or the VST3 SDK.

### CI

- The uploaded VST3 artifact path was `build/plugins/MambaSuite.so`, which the
  build never produces — the bundle lands at
  `build/Release/MambaSuite.vst3`. The VST3 bundle is now actually uploaded.
- `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` added to every configure step, so the
  workflow survives CMake 4.x runners.
- The `test` job installed only `cmake` and `g++` and still built the CLAP
  plugin, which used to need `libx11-dev`; that job could not have passed before.

- `clara_test` (the `cmake --build build --target clara_test` convenience target)
  did not depend on the test executables, so on a clean tree it ran CTest with
  nothing built: every test reported *Not Run* and the target failed with exit
  code 8. It now depends on the four tests it runs.

### Verification

- Fresh clone, clean container, no flags beyond the CMake 4.x policy shim:
  configure, build and `ctest` all succeed — **4/4 tests pass**, including
  `test_clap_plugin`, which now genuinely builds and instantiates the plugin
  (previously it could not compile here and was reported as *Not Run*).
- All three plugin artefacts build: `MambaSuite.clap`, `MambaSuiteARA.so`,
  `MambaSuite.vst3`.
- Zero-allocation guarantee re-proved on the refactored engine: 0 heap
  allocations across 4,096 `process_block()` samples (`LD_PRELOAD` counter).

## v0.1.1 — 2026-10-04

Correctness, reproducibility and performance pass, after an external review that
built the project, ran its tests and benchmarked the engine
(`docs/BLUEPRINT_COMPARISON.md`, removed 2026-10-31).

### Fixed — the repository could not be used from a fresh clone

- **Model weights were unreachable.** `models/*.bin` were Git LFS pointers and the
  account's LFS budget was exceeded (HTTP 403 for every object). A clone therefore
  contained 132-byte text files: the plugin failed to load and `test_mamba3`
  aborted with `std::bad_alloc`. LFS is removed for these files and the model is
  committed directly; `models/README.md` records the lost blobs and their oids.
- **`test_mamba3` aborted on malformed input** instead of failing. Fixtures are now
  length-validated before allocation, and `WeightLoader` rejects any file whose
  size does not exactly match the declared payload.
- **The "bit-exact" test could never pass.** It compared the R=4 time-domain engine
  against fixtures from the R=8 spectral `PerTrackProcessor` — different models. It
  is replaced by `test_python_reference`, which runs the engine's own model through
  `python/reference_forward.py`; agreement is 1.0–1.8e-3 abs / 5–9e-4 relative.
- **`python/reference_forward.py` was a `SyntaxError`** (multi-line generator in an
  f-string) and had never been importable. It also disagreed with the engine in five
  places — RoPE pairing, `B_bias`/`C_bias`, Δ conditioning, a broadcast bug in the
  D-skip, and state-normalization scope. All five now match the shipping engine.
- **CI was red on `main`**: the clap-validator download pointed at an asset that has
  never existed in any release. Pinned to the published 0.4.1 ubuntu-22.04 asset;
  `libx11-dev` added (the native GUI needs Xlib); model-pointer checks added on
  Linux and Windows.

### Changed — engine execution (no model change)

- The host block is processed layer-major in chunks of 128 samples: FiLM/Δ
  conditioning projections are evaluated once per chunk, and `in_proj`/`out_proj`
  run as register-blocked GEMMs (`gemm_blocked<BJ,BI,K>`). The SSM recurrence
  remains per-sample because it is causal. Scratch is engine-owned — the audio path
  still performs zero heap allocations.
- RoPE now computes `sin`/`cos` once per (head, angle) instead of once per
  (head, rank, angle) — 4x fewer transcendental calls per layer per sample.
- **Performance: 0.379 → 0.262 ms/sample mono (-31%), 0.419 → 0.259 ms stereo.**
  Still far from real time (~1,250% of one core per 48 kHz mono stream); see below.
- New `PROCESS_CHUNK_SIZE` (128, scheduling) is distinct from `MAX_CHUNK_SIZE`
  (64, model semantics, must match training).

### Added

- `test_perf_budget` — per-sample cost against a same-machine calibration loop,
  failing CI if the ratio exceeds 3.0. Real-time cost now has a guard; previously
  every numerical test could pass while the engine got slower.
- `test_numeric_sensitivity` — reports drift under a 1-ULP input perturbation.
- `python/tools/dump_engine_reference.py` — generates the Python↔C++ fixtures from
  the model the engine actually loads, with provenance in `ref_meta.txt`;
  `dump_reference_output.py` is now a deprecated shim.
- `models/README.md`, `docs/BLUEPRINT_COMPARISON.md`.

### Known issues carried forward

- **Not real time.** ~12–24x too slow for stereo; the remaining lever is model size
  (`d_model`, `in_proj`, MIMO rank), not kernel tuning — the GEMM is already at the
  CPU's floating-point issue limit.
- **Numerical drift.** The float32 recurrence diverges from a float64 oracle by
  2.0% of peak within 12 ms and 7.3% within 93 ms; peak state saturates the
  4096-sample clamp, so different CPUs will produce different audio.
- **`models/model.bin` is an untrained fixture**, not the trained autoencoder the
  v0.1.0 notes described (the trained blob was byte-identical to the fixture by oid,
  and is now unavailable).


## v0.1.0 — 2026-07-09

First tagged release. Version numbering starts at 0.1.0: the earlier internal
"1.x" numbers (preserved in git history as `docs/CHANGELOG.md`) predated
any release and overstated maturity.

### What this is

A working, Linux-stable audio plugin suite running a custom Mamba-3 SSM
inference engine — no ONNX Runtime, pure C++ over mmap'd flat binary weights.
The shipping model is an identity autoencoder, briefly trained, with an
audible effect: a proof of the engine and pipeline, not a finished product.

### Engine

- Mamba-3 R=4 time-domain SSM: RoPE rotation, trapezoidal integration,
  multi-head MIMO rank 4 (d_model=128, d_state=32, 6 layers, ~1.66M params)
- Per-sample processing, zero heap allocation on the audio thread
- Flat binary weight format (V2) with header validation and mmap loading
  (heap read on Windows)
- Bit-exact Python↔C++ equivalence test plus 60s long-run stability test

### Plugin targets

- `MambaSuite.clap` — CLAP audio effect (bypass, wet/dry, intensity;
  click-free 50ms bypass crossfade)
- `MambaSuite.vst3` — VST3 via clap-wrapper (loads in Ableton Live)
- `MambaSuiteARA.so` — ARA 2.0 extension library (scaffolding; no real-time
  conditioning yet)

### Training pipeline (Python)

- `python/training/train_local_radeon.py` — trains the current R=4 engine
  (local ROCm), exports `model.bin`
- `python/training/train_clara.py` — R=8 PerTrackProcessor target
  architecture (spectral-domain; C++ engine rewrite is the next milestone)
- MR-STFT + Mel-L1 + SI-SDR losses, round-trip export validation

### Infrastructure

- CMake + FetchContent (CLAP SDK, ARA SDK 2.3.0, clap-wrapper v0.9.1),
  presets for Linux/macOS/Windows
- CI on ubuntu-22.04 / macos-14 / windows-2022: build, symbol checks,
  clap-validator, model round-trip validation, CTest
- pre-commit: clang-format, black, ruff
- Mamba-1/ONNX era fully retired to `archive/mamba1-onnx-era/` (since removed from the tree; see git history)

### Known limitations

- GUI deferred — generic host editor only
- macOS/Windows builds compile in CI but are not hand-tested in a DAW
- ARA content reader not implemented
- Single briefly-trained model; per-effect variants (Saturator, Compressor,
  Denoiser) are planned, not built
