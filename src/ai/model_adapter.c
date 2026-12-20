#include "ai/model_adapter.h"

#include <string.h>

#include "core/sne_memory.h"

typedef struct SneRegistryEntry {
    SneBackendKind kind;
    SneAdapterOps  ops;
    int            used;
} SneRegistryEntry;

struct SneModelAdapter {
    SneBackendKind kind;
    SneAdapterOps  ops;
    SneModelInfo   info;
    void          *context;
    int            loaded;
};

static SneRegistryEntry g_registry[SNE_ADAPTER_MAX_BACKENDS];
static size_t g_registry_used = 0u;

size_t sne_adapter_dtype_size(SneDataType dtype)
{
    switch (dtype) {
    case SNE_DTYPE_F32:
        return 4u;
    case SNE_DTYPE_F64:
        return 8u;
    case SNE_DTYPE_I8:
        return 1u;
    case SNE_DTYPE_U8:
        return 1u;
    case SNE_DTYPE_I32:
        return 4u;
    case SNE_DTYPE_I64:
        return 8u;
    case SNE_DTYPE_UNKNOWN:
    default:
        return 0u;
    }
}

const char *sne_adapter_backend_name(SneBackendKind kind)
{
    switch (kind) {
    case SNE_BACKEND_NONE:
        return "none";
    case SNE_BACKEND_NATIVE:
        return "native";
    case SNE_BACKEND_ONNXRUNTIME:
        return "onnxruntime";
    case SNE_BACKEND_LITERT:
        return "litert";
    case SNE_BACKEND_GGML:
        return "ggml";
    default:
        return "unknown";
    }
}

static SneStatus sne_adapter_check_spec(const SneTensorSpec *spec)
{
    size_t unit;
    size_t total;
    size_t product;
    size_t next;
    uint32_t i;

    if (spec == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (spec->dtype == SNE_DTYPE_UNKNOWN) {
        return SNE_ERR_INVALID_FORMAT;
    }
    unit = sne_adapter_dtype_size(spec->dtype);
    if (unit == 0u) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (spec->rank == 0u || spec->rank > SNE_ADAPTER_MAX_DIMS) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (spec->elem_count == 0u) {
        return SNE_ERR_INVALID_FORMAT;
    }
    product = 1u;
    for (i = 0u; i < spec->rank; ++i) {
        if (spec->dims[i] <= 0) {
            return SNE_ERR_INVALID_FORMAT;
        }
        if (sne_check_mul_overflow(product, (size_t)spec->dims[i], &next) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }
        product = next;
    }
    if (product != spec->elem_count) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (sne_check_mul_overflow(spec->elem_count, unit, &total) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }
    if (total != spec->byte_size) {
        return SNE_ERR_INVALID_FORMAT;
    }
    return SNE_OK;
}

static SneStatus sne_adapter_check_info(const SneModelInfo *info)
{
    SneStatus status;
    uint32_t i;

    if (info == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (info->abi_version != SNE_ADAPTER_ABI_VERSION) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (info->input_count == 0u || info->input_count > SNE_ADAPTER_MAX_IO) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (info->output_count == 0u || info->output_count > SNE_ADAPTER_MAX_IO) {
        return SNE_ERR_INVALID_FORMAT;
    }
    for (i = 0u; i < info->input_count; ++i) {
        status = sne_adapter_check_spec(&info->inputs[i]);
        if (status != SNE_OK) {
            return status;
        }
    }
    for (i = 0u; i < info->output_count; ++i) {
        status = sne_adapter_check_spec(&info->outputs[i]);
        if (status != SNE_OK) {
            return status;
        }
    }
    return SNE_OK;
}

void sne_adapter_reset_registry(void)
{
    memset(g_registry, 0, sizeof(g_registry));
    g_registry_used = 0u;
}

SneStatus sne_adapter_register(SneBackendKind kind, const SneAdapterOps *ops)
{
    size_t i;

    if (ops == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (kind == SNE_BACKEND_NONE) {
        return SNE_ERR_INVALID_ARG;
    }
    if (ops->load == NULL || ops->run == NULL || ops->unload == NULL) {
        return SNE_ERR_INVALID_ARG;
    }
    for (i = 0u; i < g_registry_used; ++i) {
        if (g_registry[i].used != 0 && g_registry[i].kind == kind) {
            g_registry[i].ops = *ops;
            return SNE_OK;
        }
    }
    if (g_registry_used >= SNE_ADAPTER_MAX_BACKENDS) {
        return SNE_ERR_OUT_OF_RANGE;
    }
    g_registry[g_registry_used].kind = kind;
    g_registry[g_registry_used].ops = *ops;
    g_registry[g_registry_used].used = 1;
    g_registry_used += 1u;
    return SNE_OK;
}

const SneAdapterOps *sne_adapter_lookup(SneBackendKind kind)
{
    size_t i;

    if (kind == SNE_BACKEND_NONE) {
        return NULL;
    }
    for (i = 0u; i < g_registry_used; ++i) {
        if (g_registry[i].used != 0 && g_registry[i].kind == kind) {
            return &g_registry[i].ops;
        }
    }
    return NULL;
}

SneStatus sne_adapter_create(SneBackendKind kind, SneModelAdapter **out_adapter)
{
    const SneAdapterOps *ops;
    SneModelAdapter *adapter;
    SneStatus status = SNE_OK;
    void *context = NULL;

    if (out_adapter == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_adapter = NULL;
    if (kind == SNE_BACKEND_NONE) {
        return SNE_ERR_INVALID_ARG;
    }
    ops = sne_adapter_lookup(kind);
    if (ops == NULL) {
        return SNE_ERR_INVALID_ARG;
    }
    if (ops->context_size > 0u) {
        context = sne_calloc(1u, ops->context_size, &status);
        if (context == NULL || status != SNE_OK) {
            return SNE_ERR_ALLOC_FAILED;
        }
    }
    adapter = (SneModelAdapter *)sne_calloc(1u, sizeof(*adapter), &status);
    if (adapter == NULL || status != SNE_OK) {
        SNE_SAFE_FREE(context);
        return SNE_ERR_ALLOC_FAILED;
    }
    adapter->kind = kind;
    adapter->ops = *ops;
    adapter->context = context;
    adapter->loaded = 0;
    *out_adapter = adapter;
    return SNE_OK;
}

SneStatus sne_adapter_load(SneModelAdapter *adapter, const char *path)
{
    SneStatus status;

    if (adapter == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (path == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (path[0] == '\0') {
        return SNE_ERR_INVALID_ARG;
    }
    if (adapter->ops.load == NULL) {
        return SNE_ERR_INVALID_ARG;
    }
    if (adapter->loaded != 0) {
        adapter->ops.unload(adapter->context);
        adapter->loaded = 0;
    }
    memset(&adapter->info, 0, sizeof(adapter->info));
    status = adapter->ops.load(adapter->context, path, &adapter->info);
    if (status != SNE_OK) {
        memset(&adapter->info, 0, sizeof(adapter->info));
        return status;
    }
    status = sne_adapter_check_info(&adapter->info);
    if (status != SNE_OK) {
        memset(&adapter->info, 0, sizeof(adapter->info));
        return status;
    }
    adapter->loaded = 1;
    return SNE_OK;
}

SneStatus sne_adapter_info(const SneModelAdapter *adapter, SneModelInfo *out_info)
{
    if (adapter == NULL || out_info == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (adapter->loaded == 0) {
        return SNE_ERR_INVALID_ARG;
    }
    *out_info = adapter->info;
    return SNE_OK;
}

SneStatus sne_adapter_validate_input(const SneModelAdapter *adapter, size_t input_len)
{
    if (adapter == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (adapter->loaded == 0) {
        return SNE_ERR_INVALID_ARG;
    }
    if (input_len != adapter->info.inputs[0].elem_count) {
        return SNE_ERR_OUT_OF_RANGE;
    }
    return SNE_OK;
}

SneStatus sne_adapter_run(SneModelAdapter *adapter, const float *input, size_t input_len,
                          float *output, size_t output_len)
{
    SneStatus status;

    if (adapter == NULL || input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (adapter->loaded == 0) {
        return SNE_ERR_INVALID_ARG;
    }
    status = sne_adapter_validate_input(adapter, input_len);
    if (status != SNE_OK) {
        return status;
    }
    if (output_len != adapter->info.outputs[0].elem_count) {
        return SNE_ERR_OUT_OF_RANGE;
    }
    if (adapter->ops.run == NULL) {
        return SNE_ERR_INVALID_ARG;
    }
    return adapter->ops.run(adapter->context, input, input_len, output, output_len);
}

/*
 * Stage 6.15 - the spec a caller hands to the typed run.
 *
 * The declared spec is the one the adapter holds from load. The given spec
 * has to agree with it on the type, on the element count and on the byte
 * size, and it has to be internally consistent on its own, because a spec
 * whose byte size does not follow its own width would let a caller shrink
 * a buffer the backend is about to fill.
 *
 * Stage 6.16 adds the shape. The rank and every axis are compared with the
 * declaration before the spec is measured on its own, so a caller cannot
 * hand a [2,1] buffer to a [1,2] graph that happens to hold the same number
 * of elements. The loop runs over the declared rank, which check_spec has
 * already bounded, so a given rank past the cap cannot walk past the array.
 */
static SneStatus sne_adapter_check_run_spec(const SneTensorSpec *declared,
                                            const SneTensorSpec *given)
{
    uint32_t i;

    if (declared == NULL || given == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (given->dtype != declared->dtype) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (given->elem_count != declared->elem_count) {
        return SNE_ERR_OUT_OF_RANGE;
    }
    if (given->byte_size != declared->byte_size) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (given->rank != declared->rank) {
        return SNE_ERR_INVALID_FORMAT;
    }
    for (i = 0u; i < declared->rank; ++i) {
        if (given->dims[i] != declared->dims[i]) {
            return SNE_ERR_INVALID_FORMAT;
        }
    }
    return sne_adapter_check_spec(given);
}

SneStatus sne_adapter_run_spec(SneModelAdapter *adapter,
                               const SneTensorSpec *input_spec, const void *input,
                               const SneTensorSpec *output_spec, void *output)
{
    SneStatus status;

    if (adapter == NULL || input_spec == NULL || output_spec == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (adapter->loaded == 0) {
        return SNE_ERR_INVALID_ARG;
    }
    status = sne_adapter_check_run_spec(&adapter->info.inputs[0], input_spec);
    if (status != SNE_OK) {
        return status;
    }
    status = sne_adapter_check_run_spec(&adapter->info.outputs[0], output_spec);
    if (status != SNE_OK) {
        return status;
    }
    if (adapter->ops.run_spec == NULL) {
        return SNE_ERR_INVALID_ARG;
    }
    return adapter->ops.run_spec(adapter->context, input_spec, input, output_spec, output);
}

void sne_adapter_destroy(SneModelAdapter *adapter)
{
    if (adapter == NULL) {
        return;
    }
    if (adapter->loaded != 0 && adapter->ops.unload != NULL) {
        adapter->ops.unload(adapter->context);
        adapter->loaded = 0;
    }
    SNE_SAFE_FREE(adapter->context);
    SNE_SAFE_FREE(adapter);
}
