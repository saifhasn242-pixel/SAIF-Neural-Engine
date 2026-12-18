#ifndef SNE_BACKEND_ONNX_H
#define SNE_BACKEND_ONNX_H

#include <stddef.h>
#include <stdint.h>

#include "ai/model_adapter.h"
#include "core/sne_core.h"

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
 * Defining SNE_WITH_ONNX before Stage 6.5 lands is a hard error on purpose:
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
 * out. The large OrtApi table stays behind the header that Stage 6.6 will
 * bring in.
 *
 * get_api is not called yet. It is declared so that the layout matches and
 * so that Stage 6.6 can ask for a versioned table through it.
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

#ifdef __cplusplus
}
#endif

#endif /* SNE_BACKEND_ONNX_H */
