#ifndef SNE_BACKEND_ONNX_H
#define SNE_BACKEND_ONNX_H

#include <stddef.h>
#include <stdint.h>

#include "ai/model_adapter.h"
#include "core/sne_core.h"

/*
 * Stage 6.7 - the header probe.
 *
 * Stage 6.5 and Stage 6.6 resolved OrtGetApiBase at run time because the
 * header was not on the machine. The large OrtApi table cannot be spelled
 * out by hand: it is a struct of function pointers whose order is part of
 * the ABI, and one wrong slot corrupts memory at the first call. So the
 * table has to come from onnxruntime_c_api.h itself.
 *
 * This stage makes the build ask for that header instead of assuming it.
 * SNE_ONNX_HEADER_AVAILABLE is 1 when the compiler can see
 * <onnxruntime_c_api.h> and 0 otherwise, and SNE_ONNX_API_VERSION is
 * ORT_API_VERSION from the header, or 0 when there is no header. Nothing
 * is downloaded and nothing is linked, so the default build keeps the
 * behaviour it had in Stage 6.6.
 *
 * sne_backend_onnx_resolve_api asks the bound OrtApiBase for the versioned
 * table. Without the header it refuses with SNE_ERR_INVALID_ARG and stores
 * nothing. With the header it calls get_api(SNE_ONNX_API_VERSION) and keeps
 * the result in sne_backend_onnx_api_table.
 */
#if defined(__has_include)
#if __has_include(<onnxruntime_c_api.h>)
#define SNE_ONNX_HEADER_AVAILABLE 1
#else
#define SNE_ONNX_HEADER_AVAILABLE 0
#endif
#else
#define SNE_ONNX_HEADER_AVAILABLE 0
#endif

#if SNE_ONNX_HEADER_AVAILABLE
#include <onnxruntime_c_api.h>
#define SNE_ONNX_API_VERSION ((uint32_t)ORT_API_VERSION)
#else
#define SNE_ONNX_API_VERSION ((uint32_t)0)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Stage 6.4 - the ONNX Runtime seam.
 *
 * This stage adds the compile time switch, not the library call. The whole
 * ONNX body is guarded by SNE_WITH_ONNX, and the default build defines
 * nothing, so the engine keeps compiling and testing on a machine that has
 * no onnxruntime headers and no onnxruntime.dll.
 *
 * sne_backend_onnx_compiled reports which side of the switch was built.
 * sne_backend_onnx_register refuses with SNE_ERR_INVALID_ARG when the
 * library is absent, and the registry is left untouched, so a caller can
 * probe for the backend without special casing the build.
 *
 * Defining SNE_WITH_ONNX before Stage 6.7 lands is a hard error on purpose:
 * a silent no-op would look like support that does not exist.
 */

int sne_backend_onnx_compiled(void);

SneStatus sne_backend_onnx_register(void);

const SneAdapterOps *sne_backend_onnx_ops(void);

/*
 * Stage 6.5 - the run time probe.
 *
 * The header and the import library are not on the machine, so the engine
 * does not link against ONNX Runtime at all. It opens onnxruntime.dll at run
 * time and resolves OrtGetApiBase, which returns a pointer to OrtApiBase.
 * That structure is two function pointers and it has been stable since the
 * first release, so it is the only part of the ONNX ABI this header spells
 * out. The large OrtApi table stays behind the header that Stage 6.7 will
 * bring in.
 */

#if defined(_WIN32) && !defined(_WIN64)
#define SNE_ONNX_CALL __stdcall
#else
#define SNE_ONNX_CALL
#endif

typedef struct SneOnnxApiBase {
    const void *(SNE_ONNX_CALL *get_api)(uint32_t version);
    const char *(SNE_ONNX_CALL *get_version_string)(void);
} SneOnnxApiBase;

#define SNE_ONNX_LIBRARY_NAME "onnxruntime.dll"
#define SNE_ONNX_ENTRY_POINT  "OrtGetApiBase"

int       sne_backend_onnx_bound(void);
SneStatus sne_backend_onnx_bind(const SneOnnxApiBase *api_base);
void      sne_backend_onnx_unbind(void);
SneStatus sne_backend_onnx_version(char *out_version, size_t out_size);

int       sne_backend_onnx_runtime_loaded(void);
SneStatus sne_backend_onnx_load_runtime(void);
void      sne_backend_onnx_unload_runtime(void);

/*
 * Stage 6.6 - the explicit path and the failing step.
 *
 * The probe in Stage 6.5 opened onnxruntime.dll by bare name, which the
 * Windows loader resolves against the application directory, System32 and
 * PATH in that order. On the build machine that found the inbox copy in
 * System32, and that copy does not export OrtGetApiBase, so the load failed
 * at the symbol step with SNE_ERR_INVALID_FORMAT and the caller could not
 * tell a missing library from a wrong one.
 *
 * sne_backend_onnx_load_runtime_from takes the full path, so the engine can
 * load a vendored copy next to the executable instead of whatever the
 * loader happens to find first. sne_backend_onnx_load_runtime is now a thin
 * wrapper that passes SNE_ONNX_LIBRARY_NAME to it.
 *
 * sne_backend_onnx_last_step records the step that failed during the last
 * load attempt, and SNE_ONNX_STEP_NONE means the last attempt did not fail.
 * It is reset at the start of every attempt and on unload, so it always
 * describes the most recent call and never a stale one.
 */

typedef enum SneOnnxLoadStep {
    SNE_ONNX_STEP_NONE    = 0,
    SNE_ONNX_STEP_OPEN    = 1,
    SNE_ONNX_STEP_SYMBOL  = 2,
    SNE_ONNX_STEP_ENTRY   = 3,
    SNE_ONNX_STEP_BIND    = 4,
    SNE_ONNX_STEP_API     = 5,
    SNE_ONNX_STEP_ENV     = 6,
    SNE_ONNX_STEP_SESSION = 7
} SneOnnxLoadStep;

SneStatus      sne_backend_onnx_load_runtime_from(const char *path);
SneOnnxLoadStep sne_backend_onnx_last_step(void);
const char     *sne_backend_onnx_step_name(SneOnnxLoadStep step);

/*
 * Stage 6.7 - the header probe, continued.
 *
 * sne_backend_onnx_header_available returns SNE_ONNX_HEADER_AVAILABLE, so a
 * caller can ask the build what it saw without reading a macro. The two are
 * always equal and the test suite checks that they are.
 *
 * sne_backend_onnx_api_version returns SNE_ONNX_API_VERSION, which is zero
 * when there is no header. Zero is not a valid OrtApi version, so a caller
 * that forgets to check the header gets a refusal from get_api rather than
 * a table built for the wrong layout.
 */

int         sne_backend_onnx_header_available(void);
uint32_t    sne_backend_onnx_api_version(void);
const void *sne_backend_onnx_api_table(void);
SneStatus   sne_backend_onnx_resolve_api(void);

/*
 * Stage 6.8 - the table on the load path.
 *
 * Stage 6.7 could resolve the table but nothing called it, so a successful
 * load left the seam bound and the table NULL. This stage wires the call
 * into sne_backend_onnx_load_runtime_from, after the bind and before the
 * handle is published.
 *
 * The call is guarded by SNE_ONNX_HEADER_AVAILABLE, not by SNE_WITH_ONNX.
 * The header is what decides whether a table can exist at all, so a build
 * that adds the include directory gets the table without also having to
 * define the compile switch. A build without the header skips the step
 * entirely and behaves exactly as it did in Stage 6.6.
 *
 * When the step runs and fails, SNE_ONNX_STEP_API is recorded, the seam is
 * unbound and the handle is closed, so a failed load never leaves a bound
 * seam or an open library behind. SNE_ONNX_STEP_API is the last step, so a
 * caller that sees it knows the library was real and only the versioned
 * table was refused.
 */

/*
 * Stage 6.9 - the environment and the session.
 *
 * The table is a struct of function pointers, so holding it is not the same
 * as using it. This stage makes the first two real calls through it:
 * CreateEnv builds the OrtEnv that owns the logging state, and
 * CreateSessionFromArray builds an OrtSession from model bytes.
 *
 * CreateSessionFromArray is chosen over CreateSession on purpose. The path
 * form takes ORTCHAR_T, which is wchar_t on Windows and char elsewhere, so
 * one source file cannot pass a plain char path to it without a platform
 * branch and a locale dependent conversion. The array form takes bytes and
 * a length, which is the same call on every platform, so the engine reads
 * the model itself with stdio and hands the bytes over. That read is also
 * the place where the size is checked before anything is allocated.
 *
 * Both calls are explicit and neither runs on the load path. A caller that
 * only wants the version string still pays nothing for a session, and the
 * test suite can drive the failure of each step on its own.
 *
 * The order of release is fixed and it is not cosmetic: ReleaseSession and
 * ReleaseEnv are function pointers that live inside onnxruntime.dll, so they
 * must run before the handle is closed. sne_backend_onnx_unload_runtime
 * releases the session, then the environment, then unbinds the seam, then
 * closes the library, in that order.
 */

int       sne_backend_onnx_env_ready(void);
int       sne_backend_onnx_session_ready(void);
SneStatus sne_backend_onnx_create_env(void);
SneStatus sne_backend_onnx_create_session(const char *model_path);
void      sne_backend_onnx_release_session(void);
void      sne_backend_onnx_release_env(void);

/*
 * Stage 6.10 - the shape of the model.
 *
 * Holding a session is not the same as knowing what it wants. This stage
 * reads the graph through the same table: how many inputs and outputs the
 * session declares, and what they are called.
 *
 * The counts are out parameters and not return values, because zero is a
 * legitimate count and a return value of zero could not be told apart from
 * a refusal. Every refusal writes zero first, so a caller that ignores the
 * status still cannot read a stale number.
 *
 * The names are copied into a buffer the caller owns, in the same
 * (buffer, size) form as sne_backend_onnx_version, and a buffer that is too
 * short reports SNE_ERR_OVERFLOW and is left empty. The runtime allocates
 * the name with its own allocator, so it is copied and then released with
 * allocator->Free and never with free: the two allocators are different and
 * mixing them corrupts the heap on the first release.
 *
 * SessionGetInputName and SessionGetOutputName are the only name calls this
 * header offers. The Allocated variants do not exist in the vendored header,
 * so the default allocator is fetched with GetAllocatorWithDefaultOptions
 * and passed explicitly.
 */

SneStatus sne_backend_onnx_session_input_count(size_t *out_count);
SneStatus sne_backend_onnx_session_output_count(size_t *out_count);
SneStatus sne_backend_onnx_session_input_name(size_t index, char *out_name, size_t out_size);
SneStatus sne_backend_onnx_session_output_name(size_t index, char *out_name, size_t out_size);

/*
 * Stage 6.11 - the run.
 *
 * Knowing the shape is not the same as using it. This stage makes the first
 * call that produces a number: Run, with one float32 input and one float32
 * output.
 *
 * The tensor is built around the caller buffer and not copied into a new
 * one, so CreateTensorWithDataAsOrtValue is used and the buffer has to stay
 * alive until Run returns. The header says so itself: p_data is owned by
 * the caller and ReleaseValue will not release it. The shape is read from
 * the session through SessionGetInputTypeInfo, so a model of a different
 * rank works without a change here.
 *
 * CastTypeInfoToTensorInfo returns a borrowed pointer, not an owned one. It
 * dies with the OrtTypeInfo it came from, so ReleaseTypeInfo is called once
 * and the tensor info is never released on its own.
 *
 * Every refusal writes zero to out_length first, so a caller that ignores
 * the status cannot read a stale count. An input length that does not match
 * the declared element count reports SNE_ERR_INVALID_ARG before any tensor
 * is created, and an output buffer that is too small reports
 * SNE_ERR_OVERFLOW and is left untouched.
 */

SneStatus sne_backend_onnx_run(const float *input, size_t input_length,
                               float *output, size_t output_capacity,
                               size_t *out_length);

/*
 * Stage 6.12 - the table.
 *
 * Stage 6.11 proved the call; this stage makes it reachable. The free
 * function is wrapped in a SneAdapterOps table so the generic runner can
 * use it without knowing that ONNX exists.
 *
 * context_size is zero on purpose. The environment and the session are file
 * scope state in backend_onnx.c, not per adapter state, so the table asks
 * for no context and receives NULL. That also means one session at a time:
 * load refuses while a session is ready instead of letting create_session
 * return its idempotent SNE_OK and silently reuse a graph that belongs to
 * another model.
 *
 * sne_backend_onnx_ops returns the table only in a build that saw the
 * header, and sne_backend_onnx_register forwards it to the registry. The
 * default build keeps returning NULL and SNE_ERR_INVALID_ARG, so the
 * registry stays empty exactly as it did in Stage 6.11.
 */

#ifdef __cplusplus
}
#endif

#endif /* SNE_BACKEND_ONNX_H */
