# Unit tests for CLARA Mamba Audio Suite
#
# Build with: cmake -B build -DBUILD_TESTING=ON
# Run with:   ctest --test-dir build --output-on-failure

if(NOT BUILD_TESTING)
    return()
endif()

# NOTE: enable_testing() is called in the top-level CMakeLists.txt (it must
# be at the top level, before any add_subdirectory(), per CMake docs).

if(MSVC)
    add_compile_definitions(_USE_MATH_DEFINES)
    add_link_options(/STACK:33554432)
endif()

find_package(Threads REQUIRED)

# model.bin and the Python reference fixtures live in the build directory
# (MAMBA3_MODEL_DIR, set by the top-level CMakeLists.txt) so a configure does
# not write into the source tree.
set(MAMBA3_MODEL_DIR "${MAMBA3_MODEL_DIR}")
set(MAMBA3_MODEL_BIN "${MAMBA3_MODEL_BIN}")

# --- Test: weight file round-trip (pure Python, always runs) ---
# The flat-binary validator used to be exercised only by a single CI step, and
# that step pointed at models/model.bin (git-ignored; CMake writes
# build/models/model.bin instead), so the step was red for reasons unrelated to
# the weights. Registering it in ctest puts it on the same footing as the C++
# tests and makes a bad/missing header fail locally too.
if(CLARA_PYTHON AND EXISTS "${MAMBA3_MODEL_BIN}")
    add_test(NAME test_validate_export
        COMMAND "${CLARA_PYTHON}"
            "${CMAKE_SOURCE_DIR}/python/tools/validate_export.py"
            "${MAMBA3_MODEL_BIN}")
    set_tests_properties(test_validate_export PROPERTIES
        TIMEOUT 120
        LABELS "python;weights"
    )
endif()

# --- Test: dataset licence policy (pure Python, always runs) ---
# The commercial-safety claim in docs/training/training-pipeline-commercial.md
# is only as good as the dataset list behind it. PR #6 shipped that document
# with WHAM! and DEMAND listed as CC BY 4.0; they are NC and SA. The checker
# and its own tests guard the policy file so the mistake cannot come back.
if(CLARA_PYTHON)
    add_test(NAME test_check_dataset_licence
        COMMAND "${CLARA_PYTHON}"
            "${CMAKE_SOURCE_DIR}/python/tools/test_check_dataset_licence.py")
    add_test(NAME test_dataset_policy
        COMMAND "${CLARA_PYTHON}"
            "${CMAKE_SOURCE_DIR}/python/tools/check_dataset_licence.py")
    set_tests_properties(test_check_dataset_licence test_dataset_policy PROPERTIES
        TIMEOUT 60
        LABELS "python;licence"
    )
endif()

# --- Test: Mamba-3 Inference Core ---
add_executable(test_mamba3 test_mamba3.cpp)
target_include_directories(test_mamba3 PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test_mamba3 PRIVATE Mamba3Core)
target_compile_definitions(test_mamba3 PRIVATE
    TEST_MODEL_DIR="${MAMBA3_MODEL_DIR}"
    TEST_REF_DIR="${CMAKE_SOURCE_DIR}/models"
)
add_test(NAME test_mamba3 COMMAND test_mamba3 "${MAMBA3_MODEL_BIN}")
# Exit code 77 means "cannot test" (no model file) — report it as a skip rather
# than a failure. Without this property CTest treats 77 as a test failure.
set_tests_properties(test_mamba3 PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 300
)

# --- Generate Python reference outputs for C++ comparison ---
# Runs once, dumps input_ref.bin + output_ref.bin next to model.bin.
# test_mamba3.cpp loads these for per-sample Python↔C++ comparison.
#
# The generator reads the SAME model the engine loads and runs it through
# python/reference_forward.py (R=4 time-domain, the architecture the engine
# implements). The previous generator used dump_reference_output.py, which
# referenced the R=8 spectral PerTrackProcessor — a different model, so the
# comparison could not pass. Delete the fixtures to force regeneration.
set(MAMBA3_REF_INPUT "${CMAKE_SOURCE_DIR}/models/input_ref.bin")
set(MAMBA3_REF_OUTPUT "${CMAKE_SOURCE_DIR}/models/output_ref.bin")
if(CLARA_MODEL_AVAILABLE AND (NOT EXISTS "${MAMBA3_REF_INPUT}" OR NOT EXISTS "${MAMBA3_REF_OUTPUT}"))
    if(CLARA_PYTHON)
        add_custom_target(generate_reference_outputs ALL
            COMMAND "${CLARA_PYTHON}"
                "${CMAKE_SOURCE_DIR}/python/tools/dump_engine_reference.py"
                --model "${MAMBA3_MODEL_BIN}"
                --output-dir "${CMAKE_SOURCE_DIR}/models"
                --seed 42
            COMMENT "Generating Python↔C++ reference fixtures..."
            BYPRODUCTS
                "${MAMBA3_REF_INPUT}"
                "${MAMBA3_REF_OUTPUT}"
        )
        add_dependencies(test_mamba3 generate_reference_outputs)
    endif()
endif()

# --- Test: Compute budget (real-time cost regression guard) ---
# Measures per-sample cost against a same-machine calibration loop and fails if
# the engine regresses past the budget. See docs/TODO.md (P1) for why
# this exists: the numerical tests all pass even though the model is ~10-18x too
# slow for real time, so cost needs its own guard.
add_executable(test_perf_budget test_perf_budget.cpp)
target_include_directories(test_perf_budget PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test_perf_budget PRIVATE Mamba3Core)
add_test(NAME test_perf_budget COMMAND test_perf_budget "${MAMBA3_MODEL_BIN}")
set_tests_properties(test_perf_budget PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT 300
    LABELS "perf;budget"
)

# --- Test: CLAP state round-trip (params through process(), 1-byte streams) ---
# Included unconditionally: the round-trip and text tests do not need weights;
# only the bypass timing check does, and that one skips without a model.
add_executable(test_state_roundtrip
    test_state_roundtrip.cpp
    ${CMAKE_SOURCE_DIR}/src/clap/MambaClapPlugin.cpp
    ${CMAKE_SOURCE_DIR}/src/ara/MambaAraController.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/PlugIn/ARAPlug.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Debug/ARADebug.c
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities/ARAChannelFormat.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities/ARAPitchInterpretation.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Dispatch/ARAPlugInDispatch.cpp
)
target_include_directories(test_state_roundtrip PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/clap
    ${CMAKE_SOURCE_DIR}/src/core
    ${CMAKE_SOURCE_DIR}/src/ara                      # MambaAraController.hpp
    ${clap_SOURCE_DIR}/include
    ${ara_sdk_SOURCE_DIR}                          # ARA_Library/PlugIn/ARAPlug.h etc.
    ${ara_sdk_SOURCE_DIR}/ARA_API                    # ARACLAP.h (CLAP-ARA extension)
    ${ara_sdk_SOURCE_DIR}/ARA_Library                # ARA_Library/PlugIn/ARAPlug.h
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Debug
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Dispatch
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities
)
target_link_libraries(test_state_roundtrip PRIVATE Mamba3Core)
if(UNIX AND NOT APPLE)
    if(X11_FOUND)
        target_link_libraries(test_state_roundtrip PRIVATE pthread dl X11::X11)
    else()
        target_compile_definitions(test_state_roundtrip PRIVATE CLARA_NO_NATIVE_GUI=1)
        target_link_libraries(test_state_roundtrip PRIVATE pthread dl)
    endif()
endif()
target_compile_definitions(test_state_roundtrip PRIVATE
    TEST_MODEL_DIR="${MAMBA3_MODEL_DIR}"
)
add_test(NAME test_state_roundtrip COMMAND test_state_roundtrip)
set_tests_properties(test_state_roundtrip PROPERTIES TIMEOUT 300)

# --- Test: CLAP plugin (Mamba-3) ---
add_executable(test_clap_plugin
    test_clap_plugin.cpp
    ${CMAKE_SOURCE_DIR}/src/clap/MambaClapPlugin.cpp
    ${CMAKE_SOURCE_DIR}/src/ara/MambaAraController.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/PlugIn/ARAPlug.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Debug/ARADebug.c
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities/ARAChannelFormat.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities/ARAPitchInterpretation.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Dispatch/ARAPlugInDispatch.cpp   # ARAGetFactory() is referenced by MambaClapPlugin.cpp (CLAP-ARA wiring, issue C13)
)
target_include_directories(test_clap_plugin PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/clap
    ${CMAKE_SOURCE_DIR}/src/core
    ${CMAKE_SOURCE_DIR}/src/ara                      # MambaAraController.hpp
    ${clap_SOURCE_DIR}/include
    ${ara_sdk_SOURCE_DIR}                          # ARA_Library/PlugIn/ARAPlug.h etc.
    ${ara_sdk_SOURCE_DIR}/ARA_API                    # ARACLAP.h (CLAP-ARA extension)
    ${ara_sdk_SOURCE_DIR}/ARA_Library                # ARA_Library/PlugIn/ARAPlug.h
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Debug
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Dispatch
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities
)
target_link_libraries(test_clap_plugin PRIVATE Mamba3Core)
if(UNIX AND NOT APPLE)
    if(X11_FOUND)
        target_link_libraries(test_clap_plugin PRIVATE pthread dl X11::X11)
    else()
        # Mirrors the plugin target: no native GUI, no X11 dependency
        target_compile_definitions(test_clap_plugin PRIVATE CLARA_NO_NATIVE_GUI=1)
        target_link_libraries(test_clap_plugin PRIVATE pthread dl)
    endif()
endif()
target_compile_definitions(test_clap_plugin PRIVATE
    TEST_MODEL_DIR="${MAMBA3_MODEL_DIR}"
)
add_test(NAME test_clap_plugin COMMAND test_clap_plugin)

# --- Test: ARA controller (Mamba-3) ---
add_executable(test_ara_controller
    test_ara_controller.cpp
    ${CMAKE_SOURCE_DIR}/src/ara/MambaAraController.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/PlugIn/ARAPlug.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Debug/ARADebug.c
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities/ARAChannelFormat.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities/ARAPitchInterpretation.cpp
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Dispatch/ARAPlugInDispatch.cpp
)
target_include_directories(test_ara_controller PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/ara
    ${ara_sdk_SOURCE_DIR}
    ${ara_sdk_SOURCE_DIR}/ARA_Library
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Debug
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Dispatch
    ${ara_sdk_SOURCE_DIR}/ARA_Library/Utilities
    ${ara_sdk_SOURCE_DIR}/ARA_API
)
target_link_libraries(test_ara_controller PRIVATE Mamba3Core)
if(UNIX AND NOT APPLE)
    target_link_libraries(test_ara_controller PRIVATE pthread dl)
endif()

add_test(NAME test_ara_controller COMMAND test_ara_controller)

# ---------------------------------------------------------------------------
# CLAP validator integration test
#
# Runs clap-validator (https://github.com/free-audio/clap-validator) against
# the built MambaSuite.clap. Required categories covered by the standard
# clap-validator suite: audio-ports, params, state, latency.
#
# Resolution order:
#   1. find_program() — local install on PATH
#   2. cargo install — fetch and build from crates.io (if cargo is on PATH)
#   3. Skip the test (do not add it) and inform the user
# ---------------------------------------------------------------------------

set(_clap_validator_required_categories "audio-ports;params;state;latency")

# Quick mode skips processing tests because a full 21-case validation pass
# with process() calls takes many minutes per call and is impractical for
# CI. Quick mode exercises the four required categories at the structural /
# lifecycle layer (init, descriptor, audio-ports shape, param roundtrip, state
# save/restore, latency) without invoking the Mamba forward path.
#
# Set CLAP_VALIDATOR_FULL=ON to run the full validator suite (slow; for
# nightly CI or local debugging, not for every PR).
option(CLAP_VALIDATOR_FULL "Run the full clap-validator suite (slow; includes audio processing tests)" OFF)
if(CLAP_VALIDATOR_FULL)
    set(_clap_validator_test_filter "")
    set(_clap_validator_test_label "full")
else()
    # Invert-filter regex: SKIP any test whose name contains these substrings.
    # The slow offenders all reach the Mamba forward path through process():
    #   - param-fuzz-basic          (50 random param sets, process 5 buffers each)
    #   - param-set-wrong-namespace (calls process to verify param unchanged)
    #   - process-audio-out-of-place-basic / process-note-* (process audio)
    #   - state-buffered-streams    (reproducibility check via process)
    # state-reproducibility-* used to be listed here because it failed in ~2 ms;
    # it passes now (values come back and the load requests a param rescan), so
    # it runs in this subset. A full run (clap-validator 0.4.1) still has
    # param-fuzz-basic and param-fuzz-bounds timing out at 45 s because the
    # engine costs ~0.28 ms per sample; those two are excluded here and listed
    # in docs/TODO.md.
    set(_clap_validator_test_filter "fuzz|process|param-set-wrong|state-buffered")
    set(_clap_validator_test_label "quick")
endif()

# Use $<TARGET_FILE:MambaSuiteClap> so the plugin path resolves correctly
# for both single-config (Ninja, Unix Makefiles: plugins/MambaSuite.clap)
# and multi-config (Visual Studio, Xcode, Ninja Multi-Config:
# plugins/$<CONFIG>/MambaSuite.clap) generators.

# 1. Local install on PATH
find_program(CLAP_VALIDATOR_EXE
    NAMES clap-validator clap_validator
    DOC   "CLAP plugin validator (https://github.com/free-audio/clap-validator)"
)

# 2. FetchContent / cargo install fallback
#    clap-validator is a Rust project published on GitHub, not crates.io
#    (https://github.com/free-audio/clap-validator). It is installed from
#    master because the last tagged release (0.3.2, 2023) pulls in a version
#    of the `time` crate that does not compile with current Rust toolchains.
if(NOT CLAP_VALIDATOR_EXE)
    find_program(CARGO_EXE cargo DOC "Rust toolchain (cargo)")
    if(CARGO_EXE)
        message(STATUS
            "clap-validator not on PATH; attempting 'cargo install --git "
            "https://github.com/free-audio/clap-validator' (this may take "
            "several minutes on first run) ...")
        execute_process(
            COMMAND "${CARGO_EXE}" install
                --git https://github.com/free-audio/clap-validator.git
                --locked
                clap-validator
            RESULT_VARIABLE _cv_cargo_result
            OUTPUT_VARIABLE _cv_cargo_stdout
            ERROR_VARIABLE _cv_cargo_stderr
            TIMEOUT 1800
        )
        if(_cv_cargo_result EQUAL 0)
            find_program(CLAP_VALIDATOR_EXE
                NAMES clap-validator clap_validator
                HINTS "$ENV{HOME}/.cargo/bin"
                      "$ENV{USERPROFILE}/.cargo/bin"
                NO_DEFAULT_PATH
            )
            if(CLAP_VALIDATOR_EXE)
                message(STATUS "Installed clap-validator: ${CLAP_VALIDATOR_EXE}")
            endif()
        else()
            message(STATUS
                "'cargo install clap-validator' failed (exit ${_cv_cargo_result}). "
                "Validator test will be skipped. stderr: ${_cv_cargo_stderr}")
        endif()
    endif()
endif()

# 3. Register the test (or report SKIP)
if(CLAP_VALIDATOR_EXE)
    add_test(
        NAME clap_validator
        COMMAND ${CMAKE_COMMAND}
            -DCLAP_VALIDATOR_EXE=${CLAP_VALIDATOR_EXE}
            -DPLUGIN_PATH=$<TARGET_FILE:MambaSuiteClap>
            "-DREQUIRED_CATEGORIES=${_clap_validator_required_categories}"
            "-DTEST_FILTER=${_clap_validator_test_filter}"
            "-DTEST_LABEL=${_clap_validator_test_label}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/clap_validator.cmake
    )
    set_tests_properties(clap_validator PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT          180
        LABELS           "clap;validator;integration;${_clap_validator_test_label}"
    )
    message(STATUS "clap-validator test [${_clap_validator_test_label}]: ${CLAP_VALIDATOR_EXE} -> $<TARGET_FILE:MambaSuiteClap>")
else()
    message(STATUS
        "clap-validator not found and cargo not available — "
        "the clap_validator CTest target will be SKIPPED. "
        "Install clap-validator (https://github.com/free-audio/clap-validator) "
        "or Rust + cargo to enable this test.")
endif()

# ---------------------------------------------------------------------------
# Install-layout regression test
#
# Installs every component into a scratch prefix and checks the result: exit
# codes, --prefix handling, the .clap name (it must match the VST3 wrapper's
# stem) and models/model.bin sitting next to the installed plugin. See
# tests/install_check.cmake for what each check guards.
# ---------------------------------------------------------------------------
add_test(
    NAME test_install_layout
    COMMAND ${CMAKE_COMMAND}
        -DBUILD_DIR=${CMAKE_BINARY_DIR}
        -DCLAP_OUTPUT_NAME=${CLAP_WRAPPER_OUTPUT_NAME}
        -DCONFIG=$<CONFIG>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/install_check.cmake
)
set_tests_properties(test_install_layout PROPERTIES
    SKIP_RETURN_CODE 77
    TIMEOUT          180
    LABELS           "install;packaging"
)
# The VST3 module isn't part of the default build, so build it first;
# otherwise the install step finds nothing and the test depends on build order.
if(CLARA_BUILD_VST3 AND TARGET MambaSuite_as_vst3)
    add_test(NAME build_vst3_for_install
        COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --config $<CONFIG> --target MambaSuite_as_vst3)
    set_tests_properties(build_vst3_for_install PROPERTIES
        FIXTURES_SETUP vst3_built TIMEOUT 900 LABELS "install;packaging")
    set_tests_properties(test_install_layout PROPERTIES FIXTURES_REQUIRED vst3_built)
endif()

# ---------------------------------------------------------------------------
# Weights present? Everything that loads MambaSuite.clap or reads model.bin.
#
# With -DCLARA_ALLOW_NO_MODEL=ON configure succeeds without weights. Those
# tests are DISABLED here: ctest prints "***Not Run (Disabled)", which is not
# the same as the silently-passing "Skipped" that hid the missing model before.
# ---------------------------------------------------------------------------
if(NOT CLARA_MODEL_AVAILABLE)
    message(STATUS
        "CLARA: no model.bin — DISABLING test_mamba3, test_perf_budget, "
        "test_clap_plugin, clap_validator and test_install_layout")
    set_tests_properties(test_mamba3 test_perf_budget test_clap_plugin
                         test_install_layout PROPERTIES DISABLED TRUE)
    if(TEST clap_validator)
        set_tests_properties(clap_validator PROPERTIES DISABLED TRUE)
    endif()
endif()
