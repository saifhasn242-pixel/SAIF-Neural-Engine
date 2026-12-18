#ifndef SNE_BACKEND_ONNX_H
#define SNE_BACKEND_ONNX_H

#include "ai/model_adapter.h"
#include "core/sne_core.h"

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

#endif /* SNE_BACKEND_ONNX_H */
