#ifndef SNE_BACKEND_NATIVE_H
#define SNE_BACKEND_NATIVE_H

#include "ai/model_adapter.h"
#include "core/sne_core.h"

/*
 * Stage 6.3 - the native backend.
 *
 * This is the first real backend behind the Stage 6.2 interface, and the
 * only one that needs no external library. It reads a .sne file through
 * sne_network_load and executes it through sne_network_forward, so the
 * adapter boundary is exercised end to end on a real trained model before
 * any ONNX Runtime binary is involved.
 *
 * The model is described to the engine as one rank two input of shape
 * 1 x input_width and one rank two output of shape 1 x output_width, both
 * SNE_DTYPE_F32. The engine works in float; the network works in sne_real,
 * and the conversion happens inside the backend, never across the boundary.
 *
 * sne_backend_native_register installs the table under SNE_BACKEND_NATIVE
 * and is idempotent. It returns SNE_ERR_NULL_PTR only if the registry
 * rejects a NULL table, which cannot happen here, so in practice it returns
 * SNE_OK or SNE_ERR_OUT_OF_RANGE when the registry is full.
 */

SneStatus sne_backend_native_register(void);

/* Exposed for tests only; the engine never needs the raw table. */
const SneAdapterOps *sne_backend_native_ops(void);

#endif /* SNE_BACKEND_NATIVE_H */
