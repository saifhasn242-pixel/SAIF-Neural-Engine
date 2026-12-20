# SAIF Neural Engine (SNE) — Gate 6 Exit Review

- **Version:** 1.1 (Exit Review record for Gate 6)
- **Branch:** `gate4-stage4.1`
- **Head at writing:** `9ecca7a` — Stage 6.17: record Gate 6 status and verification in the specification
- **Review opened:** December 21, 2026
- **Review status:** Pending — the clean-clone confirmation is not yet recorded

## 1. Purpose

This record decides whether Gate 6 may be closed. It does not replace the main specification `PROJECT_SPEC_V1.1_Stage3.4_Updated.md`, and it does not replace `PROJECT_SPEC_V1.1_Stage6.16_Addendum.md`, which remains the authoritative statement of the Gate 6 status block. It adds one thing those two files do not carry: the exit criteria, the evidence behind each one, and the sign-off.

A criterion is marked Met only when a build in this repository produced the number written beside it. A criterion with no such build is marked Pending, whatever the expectation.

## 2. Exit Criteria

| # | Criterion | Evidence | Status |
|---|---|---|---|
| 1 | The adapter suite passes | `test_model_adapter.exe`: 102 passed, 0 failed | Met |
| 2 | The ONNX seam passes in the default build | `test_backend_onnx.exe`: 200 passed, 0 failed | Met |
| 3 | The ONNX seam passes in the header build | `test_backend_onnx_onnx.exe`: 200 passed, 0 failed | Met |
| 4 | No compiler warning under `-Wall -Wextra -Wpedantic` | No `warning:` line in any of the three builds | Met |
| 5 | The main engine build is untouched by Gate 6 | No new file entered `SRC` in `Makefile` | Met |
| 6 | A clean clone reproduces the suites | `mingw32-make clean` then `mingw32-make test` | Pending |
| 7 | The Gate 6 status is written down | `PROJECT_SPEC_V1.1_Stage6.16_Addendum.md` at `9ecca7a` | Met |
| 8 | No test needs an untracked artifact | The typed-run block registers a fake table inside the test | Met |

## 3. Recorded Evidence

| Executable | Build flags | Checks | Result |
|---|---|---|---|
| `test_model_adapter.exe` | `-Iinclude` | 102 | 102 passed, 0 failed |
| `test_backend_onnx.exe` | `-Iinclude` | 200 | 200 passed, 0 failed |
| `test_backend_onnx_onnx.exe` | `-Iinclude -Ithird_party/onnxruntime/include` | 200 | 200 passed, 0 failed |

All three were built with `gcc -std=c11 -Wall -Wextra -Wpedantic -g` and linked with `-lm`. None of them read `onnxruntime.dll` and none of them read `models/tiny_identity.onnx`: the typed-run block builds its own table, so the 22 checks of Stage 6.15 and the 15 checks of Stage 6.16 run on a machine with neither the runtime nor the model file present.

The `shape:` block of Stage 6.16 was observed complete in all fifteen lines, from `shape: the fake table registers` to `shape: the refused runs left the model usable`. The `spec:` line `spec: a float spec is refused on an int64 graph` was observed in both ONNX builds.

## 4. Clean-Clone Procedure

Criterion 6 is the only one still open. It is run on a fresh clone so that no stale object file can stand in for a build:

```powershell
git clone https://github.com/saifhasn242-pixel/SAIF-Neural-Engine.git sne-exit
cd sne-exit
git checkout gate4-stage4.1
git log --oneline -1
mingw32-make clean
mingw32-make test
```

The expected head is `9ecca7a`. The expected outcome is twenty-three test executables built without a warning and run in the order listed in the `test` target, each ending in `0 failed`. The aggregate count is recorded below once the run exists.

## 5. Coverage Findings

The `test` target in `Makefile` lists twenty-three binaries in `TEST_BINS`. Two consequences follow, and both are recorded here rather than left implicit:

1. `test_backend_onnx.exe` is built by the `test` target with `-Iinclude` only, so `mingw32-make test` exercises the default build of the seam and not the header build. The header build is confirmed by hand with the extra include path, as it was in Stage 6.16.
2. The `clean` target removes the twenty-three binaries and the three demos, but it does not remove `test_backend_onnx_onnx.exe`, because that name is not in the list. A clean clone is unaffected, since the file never exists there; a reused working tree can keep a stale header-build binary across a `clean`.

Neither finding blocks the exit. Both are recorded so that Gate 7 does not inherit them as assumptions.

## 6. Open Items Carried Into Gate 7

1. No physical `int64` model sits in `models/`. The type and shape refusals are covered through the fake table and the adapter boundary, and a real graph would need a runtime to be validated before it entered the repository.
2. Mixed dtype graphs are deferred. The run path requires the input type to equal the output type.
3. `third_party/`, `onnxruntime.dll` and `models/tiny_identity.onnx` remain untracked in the working tree.
4. The header build is invoked by hand with `-Ithird_party/onnxruntime/include`; the `Makefile` target builds the default variant.

## 7. Sign-Off

| Item | Value |
|---|---|
| Gate 6 exit | Pending |
| Criteria met | 7 of 8 |
| Criteria pending | 1 — the clean-clone run |
| Blocking defect found | None |
| Next gate | Gate 7, not opened |

This table is updated to `Met` and `Passed` only after the clean-clone output has been read and its numbers written into Section 3.
