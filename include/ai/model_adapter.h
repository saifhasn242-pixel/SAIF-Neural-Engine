#ifndef SNE_MODEL_ADAPTER_H
#define SNE_MODEL_ADAPTER_H

#include <stddef.h>
#include <stdint.h>

#include "core/sne_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SNE_ADAPTER_ABI_VERSION  1u
#define SNE_ADAPTER_MAX_DIMS     4u
#define SNE_ADAPTER_MAX_IO       8u
#define SNE_ADAPTER_NAME_MAX     32u
#define SNE_ADAPTER_MAX_BACKENDS 8u

/*
 * Element type of a tensor as declared by a backend.
 * SNE_DTYPE_UNKNOWN is never valid inside a loaded model.
 */
typedef enum SneDataType {
    SNE_DTYPE_UNKNOWN = 0,
    SNE_DTYPE_F32     = 1,
    SNE_DTYPE_F64     = 2,
    SNE_DTYPE_I8      = 3,
    SNE_DTYPE_U8      = 4,
    SNE_DTYPE_I32     = 5,
    SNE_DTYPE_I64     = 6
} SneDataType;

/*
 * Backend identity. SNE_BACKEND_NONE is a sentinel and can never be
 * registered nor instantiated.
 */
typedef enum SneBackendKind {
    SNE_BACKEND_NONE        = 0,
    SNE_BACKEND_NATIVE      = 1,
    SNE_BACKEND_ONNXRUNTIME = 2,
    SNE_BACKEND_LITERT      = 3,
    SNE_BACKEND_GGML        = 4
} SneBackendKind;

/*
 * Static description of one tensor.
 * elem_count must equal the product of the first rank entries of dims,
 * and byte_size must equal elem_count times the width of dtype.
 * Both invariants are enforced by sne_adapter_load.
 */
typedef struct SneTensorSpec {
    char       name[SNE_ADAPTER_NAME_MAX];
    SneDataType dtype;
    uint32_t   rank;
    int64_t    dims[SNE_ADAPTER_MAX_DIMS];
    size_t     elem_count;
    size_t     byte_size;
} SneTensorSpec;

/*
 * Everything the engine is allowed to know about a loaded model.
 * No backend specific handle ever appears in this structure.
 */
typedef struct SneModelInfo {
    SneBackendKind backend;
    uint32_t       abi_version;
    uint32_t       input_count;
    uint32_t       output_count;
    SneTensorSpec  inputs[SNE_ADAPTER_MAX_IO];
    SneTensorSpec  outputs[SNE_ADAPTER_MAX_IO];
    size_t         parameter_count;
} SneModelInfo;

typedef struct SneModelAdapter SneModelAdapter;

/*
 * Backend operation table.
 *
 * context_size is the number of bytes the adapter allocates, zeroed, and
 * hands to load, run and unload as self. A backend that needs no state
 * declares zero and receives NULL.
 *
 * load fills out_info and returns SNE_OK on success. run receives buffers
 * whose lengths the adapter has already checked against the declared
 * element counts. unload releases backend resources but never frees self.
 * backend_name is optional and may be NULL.
 */
typedef struct SneAdapterOps {
    size_t      context_size;
    SneStatus (*load)(void *self, const char *path, SneModelInfo *out_info);
    SneStatus (*run)(void *self, const float *input, size_t input_len,
                     float *output, size_t output_len);
    void      (*unload)(void *self);
    const char *(*backend_name)(const void *self);

    /*
     * Stage 6.15 - the typed run.
     *
     * run carries float buffers and stays for the callers that already use
     * it. run_spec carries the declared SneTensorSpec of each side and a
     * void buffer, so a backend sizes the copy from byte_size instead of
     * assuming four bytes per element. The adapter checks both specs
     * against the info it holds before the call, so a caller cannot widen
     * or narrow a buffer behind the backend's back.
     *
     * The member is last on purpose: a table written with the five members
     * above still compiles and leaves run_spec NULL, and a NULL run_spec is
     * refused by sne_adapter_run_spec instead of being called.
     */
    SneStatus (*run_spec)(void *self, const SneTensorSpec *input_spec, const void *input,
                          const SneTensorSpec *output_spec, void *output);
} SneAdapterOps;

SneStatus sne_adapter_register(SneBackendKind kind, const SneAdapterOps *ops);
const SneAdapterOps *sne_adapter_lookup(SneBackendKind kind);
void sne_adapter_reset_registry(void);

SneStatus sne_adapter_create(SneBackendKind kind, SneModelAdapter **out_adapter);
SneStatus sne_adapter_load(SneModelAdapter *adapter, const char *path);
SneStatus sne_adapter_info(const SneModelAdapter *adapter, SneModelInfo *out_info);
SneStatus sne_adapter_validate_input(const SneModelAdapter *adapter, size_t input_len);
SneStatus sne_adapter_run(SneModelAdapter *adapter, const float *input, size_t input_len,
                          float *output, size_t output_len);
SneStatus sne_adapter_run_spec(SneModelAdapter *adapter,
                               const SneTensorSpec *input_spec, const void *input,
                               const SneTensorSpec *output_spec, void *output);
void      sne_adapter_destroy(SneModelAdapter *adapter);

const char *sne_adapter_backend_name(SneBackendKind kind);
size_t      sne_adapter_dtype_size(SneDataType dtype);

#ifdef __cplusplus
}
#endif

#endif /* SNE_MODEL_ADAPTER_H */
