# SAIF Neural Engine (SNE) — Gate 6 Addendum

- **Version:** 1.1 (Addendum to `PROJECT_SPEC_V1.1_Stage3.4_Updated.md`)
- **Branch:** `gate4-stage4.1`
- **Head at writing:** `9bcd66d` — Stage 6.18: open the Gate 6 exit review record
- **Last Updated:** December 21, 2026

## Project Status

This block supersedes the Project Status block in the main specification, which still reads `Gate 6 — Next`.

- Current Gate: Gate 6 — Pretrained Model Integration (Completed)
- Current Stage: Stage 6.19 completed and verified
- Latest Completed Stage: Stage 6.19 — Gate 6 exit review closed on the clean-clone run
- Gate 6 Status: Completed — Stages 6.1 through 6.19 landed, exit review closed in `PROJECT_SPEC_V1.1_Stage6.Exit_Review.md`
- Gate 5 Status: Completed
- Gate 4 Status: Completed
- Gate 3 Status: Completed
- Gate 7 Status: Not opened
- Stage 6.1 through Stage 6.19 Status: Completed and Verified

## Gate 6 Verification (December 20, 2026)

- Model Adapter Unit Tests: 102/102 PASSED
- ONNX Seam Unit Tests, default build: 200/200 PASSED
- ONNX Seam Unit Tests, header build: 200/200 PASSED
- GCC Compiler Warnings: None in all three builds under `-Wall -Wextra -Wpedantic`
- Main Engine Build: unchanged by Gate 6, no new source file entered `SRC`

| Executable | Build flags | Checks |
|---|---|---|
| `test_model_adapter.exe` | `-Iinclude` | 102 |
| `test_backend_onnx.exe` | `-Iinclude` | 200 |
| `test_backend_onnx_onnx.exe` | `-Iinclude -Ithird_party/onnxruntime/include` | 200 |

The two ONNX builds do not read `onnxruntime.dll` and do not read `models/tiny_identity.onnx`. The typed-run block registers a fake table inside the test itself, so the 22 checks of Stage 6.15 and the 15 checks of Stage 6.16 run on a machine with no runtime and no model file.

## Stage 6 Scope

Stage 6.1 Scope: Backend decision. ONNX Runtime was chosen as the first pretrained-model backend and the shape of the boundary was fixed before any code was written. No commit carries this stage; it is recorded in the message of `98f510d`.

Stage 6.2 Scope: Model adapter interface. `SneTensorSpec`, `SneModelInfo` and the `SneAdapterOps` table, plus the registry, the adapter lifecycle and the structural checks: abi version, input and output counts, rank, the product of the dimensions against `elem_count`, and `elem_count` against `byte_size`, each with an overflow guard. 87 checks.

Stage 6.3 Scope: Native backend. A `.sne` file loaded through `sne_network_load` and run through `sne_network_forward`, reporting one rank two F32 input of shape `1 x input_width` and one rank two F32 output of shape `1 x output_width`. The float to `sne_real` conversion stays inside the backend. 48 checks.

Stage 6.4 Scope: ONNX seam behind `SNE_WITH_ONNX`. The default build compiles a stub whose `ops` returns NULL and whose `register` refuses with `SNE_ERR_INVALID_ARG` while leaving the registry untouched. Defining `SNE_WITH_ONNX` before the seam was complete was a hard `#error`. 23 checks.

Stage 6.5 Scope: Runtime probe. `include/platform/sne_dynlib.h` and `src/platform/sne_dynlib.c` add open, symbol and close, guarded by `_WIN32` and stubbed elsewhere, so the rest of the engine stays ISO C11. `OrtGetApiBase` is resolved and validated, and any failure closes the handle. 56 checks.

Stage 6.6 Scope: Load by explicit path. `SneOnnxLoadStep` with five values, `sne_backend_onnx_load_runtime_from`, `sne_backend_onnx_last_step` and `sne_backend_onnx_step_name`, so a wrong library and a missing library are told apart. 76 checks.

Stage 6.7 Scope: Build-time header probe, and the versioned `OrtApi` table resolved behind it.

Stage 6.8 Scope: Header assertions gated so both builds pass, and the `OrtApi` table resolved on the load path.

Stage 6.9 Scope: `OrtEnv` and `OrtSession` created from the resolved table.

Stage 6.10 Scope: Session input and output counts and names.

Stage 6.11 Scope: Session run with one float32 input and one float32 output.

Stage 6.12 Scope: The ONNX backend registered through `SneAdapterOps`, so the adapter builds it like any other backend.

Stage 6.13 Scope: Element type read from the graph. `onnx_tensor_shape` reports the type through an optional `out_type`, `onnx_fill_spec_dtype` maps the declared ONNX element type to `SneDataType` and computes `byte_size` through `sne_check_mul_overflow`, and `onnx_fill_spec` no longer hardcodes `SNE_DTYPE_F32`. 9 checks added in both builds.

Stage 6.14 Scope: Element type read on the run path. Both tensors are asked for their type instead of passing NULL, anything that is not float is refused before a tensor exists, the byte size comes from `onnx_element_width` over the public `sne_adapter_dtype_size` table, both multiplications go through `sne_check_mul_overflow`, and the produced type is compared with the declared one before the copy. 8 checks added in both builds.

Stage 6.15 Scope: `SneTensorSpec` passed through the adapter run for I64. The adapter header gains the typed entry point, the native backend forwards it, and the ONNX run path accepts a declared `SNE_DTYPE_I64` graph. 22 checks added in both builds, taking the seam suite to 200.

Stage 6.16 Scope: Rank and axis comparison on the typed run. `sne_adapter_check_run_spec` compares `rank` and then every axis against the declaration before the call is allowed, so a declaration of `[1,2]` no longer accepts a specification of `[2,1]` whose element count and byte size happen to match. The loop runs over `declared->rank`, already capped by `SNE_ADAPTER_MAX_DIMS`. 15 checks added, taking the adapter suite to 102.

Stage 6.17 Scope: Gate 6 status recorded. `PROJECT_SPEC_V1.1_Stage6.16_Addendum.md` carries the status block, the three verification runs and the sixteen stage descriptions, and the main specification is left byte for byte unchanged.

Stage 6.18 Scope: Gate 6 exit review opened. `PROJECT_SPEC_V1.1_Stage6.Exit_Review.md` lists eight exit criteria, marks seven Met from builds that exist, and leaves the clean-clone criterion Pending. It also records two coverage findings taken from the `Makefile` itself.

Stage 6.19 Scope: Gate 6 exit review closed. The clean clone at `9bcd66d` ran `mingw32-make clean` then `mingw32-make test`, and the fourteen binaries whose output was read gave 1006 checks with 0 failed. The eighth criterion is Met, the sign-off reads Passed, and Gate 6 is closed.

## Open Items

1. No physical `int64` model sits in `models/`. The type and shape refusals are covered through the fake table and the adapter boundary, and a real graph would need a runtime to be validated before it entered the repository.
2. Mixed dtype graphs are deferred. The run path requires the input type to equal the output type.
3. `third_party/`, `onnxruntime.dll` and `models/tiny_identity.onnx` remain untracked in the working tree.
4. The header build is invoked by hand with `-Ithird_party/onnxruntime/include`; the `Makefile` target builds the default variant.

## Next Official Action

Gate 7 scope: define the next gate before any code is written. Gate 6 is closed and Gate 7 is not opened by this addendum.
