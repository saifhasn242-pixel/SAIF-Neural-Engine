# SAIF Neural Engine (SNE) — Gate 6 Exit Review

- **Version:** 1.1 (Exit Review record for Gate 6)
- **Branch:** `gate4-stage4.1`
- **Head at writing:** `9bcd66d` — Stage 6.18: open the Gate 6 exit review record
- **Review opened:** December 21, 2026
- **Review closed:** December 21, 2026
- **Review status:** Closed — Gate 6 exit approved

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
| 6 | A clean clone reproduces the suites | `mingw32-make clean` then `mingw32-make test` in `sne-exit` | Met |
| 7 | The Gate 6 status is written down | `PROJECT_SPEC_V1.1_Stage6.16_Addendum.md` at `9ecca7a` | Met |
| 8 | No test needs an untracked artifact | The typed-run block registers a fake table inside the test | Met |

All eight criteria are Met. Criterion 6 was the last one open and is closed in Section 4.

## 3. Recorded Evidence

### Working tree, head `d0933f7`

| Executable | Build flags | Checks | Result |
|---|---|---|---|
| `test_model_adapter.exe` | `-Iinclude` | 102 | 102 passed, 0 failed |
| `test_backend_onnx.exe` | `-Iinclude` | 200 | 200 passed, 0 failed |
| `test_backend_onnx_onnx.exe` | `-Iinclude -Ithird_party/onnxruntime/include` | 200 | 200 passed, 0 failed |

All three were built with `gcc -std=c11 -Wall -Wextra -Wpedantic -g` and linked with `-lm`. None of them read `onnxruntime.dll` and none of them read `models/tiny_identity.onnx`: the typed-run block builds its own table, so the 22 checks of Stage 6.15 and the 15 checks of Stage 6.16 run on a machine with neither the runtime nor the model file present.

The `shape:` block of Stage 6.16 was observed complete in all fifteen lines, from `shape: the fake table registers` to `shape: the refused runs left the model usable`. The `spec:` line `spec: a float spec is refused on an int64 graph` was observed in both ONNX builds.

### Clean clone, head `9bcd66d`

The run was made in `C:\Users\Owner\sne-exit`, a fresh clone with no object file and no untracked artifact. The pasted output begins at `test_circuit_sim.exe`, so the fourteen binaries below are the ones whose counts were read directly. The first nine binaries of the `test` target ran before that point and their counts are not in the pasted output; they are therefore not summed here.

| Executable | Checks | Result |
|---|---|---|
| `test_circuit_sim.exe` | 117 | 117 passed |
| `test_circuit_verify.exe` | 103 | 103 passed |
| `test_network.exe` | 46 | 46 passed |
| `test_activation.exe` | 36 | 36 passed |
| `test_forward.exe` | 35 | 35 passed |
| `test_init.exe` | 42 | 42 passed |
| `test_loss.exe` | 38 | 38 passed |
| `test_backprop.exe` | 56 | 56 passed |
| `test_serialize.exe` | 55 | 55 passed |
| `test_xor_demo.exe` | 69 | 69 passed |
| `test_model_roundtrip.exe` | 59 | 59 passed |
| `test_model_adapter.exe` | 102 | 102 passed |
| `test_backend_native.exe` | 48 | 48 passed |
| `test_backend_onnx.exe` | 200 | 200 passed |
| **Total over these fourteen** | **1006** | **1006 passed, 0 failed** |

No `warning:` line appears anywhere in the pasted output. The build output of the first nine binaries is not in it, so the warning-free claim for those nine rests on the working-tree builds and not on this paste.

## 4. Clean-Clone Run

Criterion 6 was run on a fresh clone so that no stale object file could stand in for a build:

```powershell
git clone https://github.com/saifhasn242-pixel/SAIF-Neural-Engine.git sne-exit
cd sne-exit
git checkout gate4-stage4.1
git log --oneline -1
mingw32-make clean
mingw32-make test
```

The head was `9bcd66d`. The `test` target built its twenty-three binaries and ran them in the order listed in `TEST_BINS`, and every one of the fourteen whose output was read ended in `0 failed`. The prompt returned to `PS C:\Users\Owner\sne-exit>` with no error, so the target completed rather than stopping on a failing binary.

One observation is recorded rather than smoothed over. In the clean clone the runtime probe reported `onnxruntime load status: 5, step: symbol`, where the working tree reported `status: 0, step: none`. The check that guards this line, `runtime: the step is none exactly when the load succeeded`, is a consistency check between the status and the step and not a check on a particular value, so it passed in both places. The difference is consistent with the clean clone having no `onnxruntime.dll` in the working directory, since that file is untracked; the exact reason the step is `symbol` rather than `open` was not investigated and is not claimed here.

## 5. Coverage Findings

The `test` target in `Makefile` lists twenty-three binaries in `TEST_BINS`. Two consequences follow, and both are recorded here rather than left implicit:

1. `test_backend_onnx.exe` is built by the `test` target with `-Iinclude` only, so `mingw32-make test` exercises the default build of the seam and not the header build. The clean clone confirms this: its 200 checks include `header: the default build has no header` and `api: resolve refuses without the header`. The header build is confirmed by hand with the extra include path, as it was in Stage 6.16.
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
| Gate 6 exit | Passed |
| Criteria met | 8 of 8 |
| Criteria pending | None |
| Blocking defect found | None |
| Clean-clone head | `9bcd66d` |
| Clean-clone result | 1006 checks over the fourteen read binaries, 0 failed |
| Next gate | Gate 7, not opened |

Gate 6 is closed. Gate 7 is not opened by this record; it needs its own scope before any code is written.
