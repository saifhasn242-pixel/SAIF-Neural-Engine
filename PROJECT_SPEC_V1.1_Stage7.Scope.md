# SAIF Neural Engine (SNE) — Gate 7 Scope

- **Version:** 1.1 (Scope record for Gate 7)
- **Branch:** `gate4-stage4.1`
- **Head at writing:** `d08deb6` — Stage 6.19: close the Gate 6 exit review on the clean-clone run
- **Written:** December 21, 2026
- **Status:** Proposed — Gate 7 not opened, no stage started

## 1. Purpose

This record fixes the scope of Gate 7 before any line of code is written for it. It follows the same rule the earlier gates followed: a stage is complete only when a build in this repository produced the number written beside it, and a criterion with no such build is Pending whatever the expectation.

Nothing in this file is a result. Every criterion in Section 5 is Pending at the time of writing, and the stage list in Section 4 is a proposal that becomes binding only when it is approved.

## 2. Starting Point

Gate 6 is closed. The exit review at `PROJECT_SPEC_V1.1_Stage6.Exit_Review.md` records eight of eight criteria Met, no blocking defect, and a clean-clone run at `9bcd66d` in which the fourteen binaries whose output was read gave 1006 checks with 0 failed. The main specification `PROJECT_SPEC_V1.1_Stage3.4_Updated.md` is unchanged at `293eb56e`, and the status block in `PROJECT_SPEC_V1.1_Stage6.16_Addendum.md` reads Gate 6 Completed and Gate 7 Not opened.

Four items were carried out of Gate 6 and are the raw material of this gate:

1. No physical `int64` model sits in `models/`.
2. Mixed dtype graphs are deferred; the run path requires the input type to equal the output type.
3. `third_party/`, `onnxruntime.dll` and `models/tiny_identity.onnx` remain untracked.
4. The header build is invoked by hand; the `Makefile` target builds the default variant, and `clean` does not remove `test_backend_onnx_onnx.exe`.

## 3. Theme

Gate 6 built a seam and proved it refuses correctly. Every type and shape refusal was proved through a fake table registered inside the test, which is why the suites run on a machine with no runtime and no model file. Gate 7 turns that seam toward real graphs: a real artifact in the repository, a real type that is not float, and a second backend behind the same `SneAdapterOps` table.

The theme is therefore: from a seam that refuses to a seam that executes.

## 4. Proposed Stages

| Stage | Scope | Exit evidence |
|---|---|---|
| 7.1 | This scope record | The file exists at a commit whose tree leaves `src/`, `include/`, `tests/` and `Makefile` byte for byte unchanged |
| 7.2 | Artifact policy. Decide whether `third_party/`, `onnxruntime.dll` and `models/tiny_identity.onnx` are vendored, fetched by a script, or left untracked with a documented manual step | A written decision, and a repository state that matches it |
| 7.3 | A real `int64` graph in `models/`, validated by a runtime before it enters the repository | A load through the adapter reporting `SNE_DTYPE_I64`, and a run whose output equals its input |
| 7.4 | Mixed dtype graphs. Replace the input-type-equals-output-type rule with an explicit conversion policy, or refuse it by name with a defined status | Checks that a mixed graph is either converted as declared or refused with a named status, and that a refused run leaves the output untouched |
| 7.5 | Build hygiene. A `test-onnx-header` target, and `clean` removing the header binary | `mingw32-make test-onnx-header` builds and runs the header suite, and `clean` leaves no `test_backend_onnx_onnx.exe` behind |
| 7.6 | A second backend behind `SneAdapterOps`, chosen from the kinds already named in the adapter | The new kind registers, builds an adapter, and passes a suite of its own without touching the ONNX path |
| 7.7 | Gate 7 exit review | A record with criteria, evidence and a sign-off, in the shape of the Gate 6 review |

Stage 7.6 is the one that needs a decision before it can be scoped: the adapter already names `SNE_BACKEND_LITERT` and `SNE_BACKEND_GGML`, and either would need its own runtime and its own artifact policy under Stage 7.2. If neither is wanted, 7.6 is dropped and the gate closes at 7.5 and 7.7.

## 5. Exit Criteria

| # | Criterion | Status |
|---|---|---|
| 1 | The adapter suite still passes at its Gate 6 count or above | Pending |
| 2 | The ONNX seam still passes in the default build at its Gate 6 count or above | Pending |
| 3 | The ONNX seam still passes in the header build at its Gate 6 count or above | Pending |
| 4 | A real `int64` graph loads and runs through the adapter | Pending |
| 5 | Mixed dtype is either converted as declared or refused with a named status | Pending |
| 6 | `mingw32-make test-onnx-header` exists and passes | Pending |
| 7 | `clean` removes every binary the `Makefile` can build | Pending |
| 8 | No compiler warning under `-Wall -Wextra -Wpedantic` in any build | Pending |
| 9 | A clean clone reproduces every suite | Pending |

Criterion 9 is deliberately last and deliberately Pending: Gate 6 closed it only after the run, and Gate 7 will not close it any earlier.

## 6. Non-Goals

Gate 7 does not train, does not add a graph optimiser, does not add a second tensor type beyond what Stage 7.3 and 7.4 require, and does not change the public `SneAdapterOps` abi version. The abi stays at one; a backend that cannot fit the existing table is out of scope rather than a reason to bump it.

Gate 7 also does not touch the main engine sources. `SRC` in the `Makefile` stays as it is, and any stage that would add a file to it needs its own justification in its own record.

## 7. Risks

1. Stage 7.3 needs a runtime to validate the graph before it enters the repository. Without one, the stage cannot be closed honestly, and a hand-written ONNX file that was never loaded would be worse than no file.
2. Stage 7.4 changes a rule the Gate 6 suites assert. The suites that assert the equality must be updated in the same commit, or they will fail for the right reason and be read as a regression.
3. Stage 7.6 doubles the artifact surface that Stage 7.2 has to decide on.
4. Vendoring a runtime binary enlarges the repository in a way that cannot be undone by a later commit.

## 8. Status

Gate 7 is not opened by this record. It needs approval of the stage list in Section 4, and a decision on Stage 7.6, before Stage 7.2 begins.
