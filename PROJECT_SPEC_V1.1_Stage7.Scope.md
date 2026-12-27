# SAIF Neural Engine (SNE) — Gate 7 Scope

- **Version:** 1.1 (Scope record for Gate 7)
- **Branch:** `gate4-stage4.1`
- **Head at writing:** `d08deb6` — Stage 6.19: close the Gate 6 exit review on the clean-clone run
- **Written:** December 21, 2026
- **Revised:** December 27, 2026 at `39574742` — criteria 7 and 8 Met, Stage 7.3f verified; evidence in Sections 9, 10, 11 and 12
- **Status:** Open — Stage 7.3 complete; criteria 7 and 8 Met, the other seven Pending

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

Item 4 is now closed on its second half. `clean` removed `test_backend_onnx_onnx.exe` at `b14e440`, and that binary turned out to be the one survivor of the `5da69ee` run — the stale artifact the item named. The header target itself is still Stage 7.5 and still Pending.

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
| 7 | `clean` removes every binary the `Makefile` can build | **Met** at `b14e440` |
| 8 | No compiler warning under `-Wall -Wextra -Wpedantic` in any build | **Met** at `2e2a51e` — default build in Section 11, tracked build in Section 12 |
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

Gate 7 is open at Stage 7.3. Criteria 7 and 8 are Met and recorded in Sections 9, 11 and 12; Stage 7.3f is verified and recorded in Section 10; the remaining seven criteria are Pending. Stage 7.6 still needs a decision before it can be scoped.

## 9. Criterion 7 — Evidence

Criterion 7 reads: `clean` removes every binary the `Makefile` can build. It took three commits, and the first two did not satisfy it.

| Commit | Change | Result of the run |
|---|---|---|
| `a3bd8b4` | Stage 7.3b: `cmd /C del` replaced by `$(RM)`, `\` replaced by `./` | `clean` died in `process_begin`; 25 binaries survived |
| `5da69ee` | Stage 7.3c: `RM` chosen by `$(OS)`, `CLEAN_BINS` a wildcard over the four lists | 24 deleted, 1 survived |
| `b14e440` | Stage 7.3d: `CLEAN_BINS` is `$(wildcard *.exe)` | 25 deleted, 0 survived |

The `a3bd8b4` run is the one worth keeping. GNU make predefines `RM` as `rm -f`, and that reading was correct; the host was the problem. `mingw32-make` on a machine without the MSYS tools has no `rm` on `PATH`, so the recipe failed before it deleted anything:

```
process_begin: CreateProcess(NULL, rm -f saif_engine.exe ...) failed.
make (e=2): The system cannot find the file specified.
Makefile:138: recipe for target 'clean' failed
```

A clean that prints an error and deletes nothing is worse than the twenty seven lines it replaced, so the failure is recorded here rather than dropped.

The `5da69ee` run deleted twenty four names and left one behind. A second `clean` then printed `clean: no binary to remove` and exited zero, which proved the recipe idempotent and proved the survivor was in none of the four lists. It was `test_backend_onnx_onnx.exe`, the stale artifact named in Section 2 item 4. Enumerating names cannot close that gap, because the gap is exactly the set of names nobody wrote down.

The `b14e440` run is the evidence for the criterion. The recipe deleted twenty five binaries including `test_backend_onnx_onnx.exe`, the count that followed was `0`, and a second `clean` printed `clean: no binary to remove` and exited zero. The same run rebuilt the twenty three test binaries and reproduced the counts unchanged: 289 in the default simplification suite, 318 in the tracked suite, and 200 passed 0 failed in the ONNX seam.

`CLEAN_BINS` is `$(wildcard *.exe)` because `.gitignore` lists `*.exe`: no binary in this tree is tracked and none is a source of truth. The glob is expanded when the recipe runs, so it sees the tree as it is at that moment. The recipe keeps its `$(if ...)` guard so an empty tree prints one line and exits zero without a leading `-` that would hide a real failure.

No compile line, no flag, no source list and no prerequisite changed across the three commits. The `$^` that passes `$(HEADERS)` to `gcc` was untouched by them and is the subject of Section 10.

## 10. Stage 7.3f — Evidence

Stage 7.3f reads: keep headers as prerequisites, not compiler inputs. Nineteen recipes used `$^` in the compile line, and `$^` is every prerequisite, so `$(HEADERS)` — thirty one header paths — was passed to `gcc` after the C sources. `gcc` ignores a `.h` on the command line when a `.c` is also present, so the build was correct and the command line was not.

The change is one substitution in those nineteen recipes: `$^` becomes `$(filter %.c,$^)`. The prerequisites are untouched, so a header edit still rebuilds every target that lists it. Five recipes already spelled their sources out by hand and were left alone, and `test_boolean_expression.exe` never listed `$(HEADERS)` and was left alone for the opposite reason.

The `b63c377` run is the evidence. Every compile line now ends at its last `.c` and goes straight to `-o`:

```
gcc -std=c11 -Wall -Wextra -Wpedantic -g -Iinclude tests/test_circuit.c src/engineering/digital_logic/circuit.c src/core/sne_memory.c src/core/sne_error.c -o test_circuit.exe -lm
```

Compare the same target at `b14e440`, where thirty one header paths sat between `sne_error.c` and `-o`. The counts did not move: 289 in the default simplification suite, 318 in the tracked suite, 200 passed 0 failed in the ONNX seam, and every per-suite total identical to the `b14e440` run. `clean` deleted twenty four binaries and the second `clean` printed nothing to remove.

One limit is recorded rather than glossed. The run filtered make output through `Select-String -Pattern 'PASSED|passed, |FAIL|rror'`, and that pattern has no `warning` in it, so a warning would not have been printed. Criterion 8 is therefore not proved by this run and stays Pending; it needs a run whose filter includes `warning` or no filter at all. Section 11 is that run.

A defect in the commit itself is also recorded. `b63c377` was built on the tree of `b14e440` instead of the tree of `984a5ec`, so it carried the `Makefile` change and silently reverted this record to its `d08deb6` text. The next commit restores the record and adds this section. The `Makefile` in `b63c377` is correct and unchanged by the repair.

## 11. Criterion 8 — Evidence, Default Build

Criterion 8 reads: no compiler warning under `-Wall -Wextra -Wpedantic` in any build. The run recorded here is the default build only.

The filter that hid warnings in Section 10 was replaced by one that names them:

```
mingw32-make clean
mingw32-make test 2>&1 | Select-String -Pattern 'warning|error|PASSED|passed, |FAIL'
```

`2>&1` is what makes the check meaningful: `gcc` writes diagnostics to stderr, and without the redirect a warning would never reach the filter. The pattern now contains `warning`, so any diagnostic line would have been printed. None was. Nineteen compile lines appear in the output and not one of them is followed by a diagnostic.

A second limit is recorded. The pattern also contains `error`, and that is why nineteen of the twenty three compile lines are visible at all: every one of them links `src/core/sne_error.c`, whose path contains the substring. The four targets that do not link it — `test_math`, `test_digital_logic`, `test_activation` and `test_loss` — never match the pattern, so their compile lines are absent from the output. Their warnings would still have been caught, because a diagnostic line contains the word `warning` whatever target produced it, but their command lines are not evidence of anything in this run. A run with no filter at all is the only way to see all twenty three.

The counts are unchanged from `b14e440` and `b63c377`: 289 in the default simplification suite, 200 passed 0 failed in the ONNX seam, and every per-suite total identical. `clean` deleted twenty four binaries before the build.

What this run does not cover is the tracked build. `mingw32-make test-track` compiles the simplification suite again with `-DSNE_MEMORY_TRACK`, which is a different command line and therefore a different build under the wording of the criterion. Until that target is run under the same filter, criterion 8 stays Pending and Section 5 says so. Section 12 is that run.

## 12. Criterion 8 — Evidence, Tracked Build

Criterion 8 is closed here. The tracked build was run under the same filter as Section 11, with the same `2>&1`:

```
mingw32-make test-track 2>&1 | Select-String -Pattern 'warning|error|PASSED|passed, |FAIL'
```

The output is one compile line and its suite. The compile line is the only one `test-track` has, and it differs from the default build in exactly the flag the criterion is about:

```
gcc -std=c11 -Wall -Wextra -Wpedantic -g -DSNE_MEMORY_TRACK -Iinclude tests/test_boolean_simplification.c src/engineering/digital_logic/boolean_simplification.c src/engineering/digital_logic/boolean_equivalence.c src/engineering/digital_logic/boolean_expression.c src/engineering/digital_logic/truth_table.c src/engineering/digital_logic/digital_logic.c src/core/sne_memory.c src/core/sne_error.c -o test_boolean_simplification_track.exe -lm
```

No diagnostic follows it. The suite then printed `allocation failures swept: 7`, `Tests passed: 318`, `Tests failed: 0`, and `All Boolean Simplification tests passed.` The 318 is the same count the tracked suite gave at `b14e440`, `b63c377` and `cd8e2fc`, so the instrumentation changed nothing it was not meant to change.

The two builds together are what the criterion asks for. The default build compiles twenty three targets without `-DSNE_MEMORY_TRACK` and Section 11 records it; the tracked build compiles one target with it and this section records it. Both are warning-free under `-Wall -Wextra -Wpedantic`, so criterion 8 is Met at `2e2a51e`.

One limit is recorded here too, and it is the same one Section 11 records. The filter contains `error`, and the tracked compile line is visible only because it links `sne_error.c`. A target that linked neither would be invisible in this output. The criterion is still satisfied, because a warning would have matched the pattern on its own text, but the visibility of a command line in this log is not evidence that the command line was clean.

Nothing in `src/`, `include/`, `tests/` or `Makefile` changed to close this criterion. It was closed by running a target that already existed under a filter that could see the thing being asked about. Seven criteria remain Pending.
