#include "ai/backend_native.h"

#include <string.h>

#include "ai/forward.h"
#include "ai/neural_network.h"
#include "ai/serialize.h"
#include "core/sne_memory.h"

typedef struct NativeContext {
    Network   network;
    sne_real *scratch;
    size_t    scratch_len;
    int       loaded;
} NativeContext;

static void native_copy_name(char *dst, const char *src)
{
    size_t i = 0u;

    if (dst == NULL || src == NULL) {
        return;
    }
    while (i + 1u < SNE_ADAPTER_NAME_MAX && src[i] != '\0') {
        dst[i] = src[i];
        i += 1u;
    }
    dst[i] = '\0';
}

static void native_release(NativeContext *ctx)
{
    if (ctx == NULL) {
        return;
    }
    if (ctx->loaded != 0) {
        sne_network_destroy(&ctx->network);
        ctx->loaded = 0;
    }
    memset(&ctx->network, 0, sizeof(ctx->network));
    SNE_SAFE_FREE(ctx->scratch);
    ctx->scratch_len = 0u;
}

static SneStatus native_fill_spec(SneTensorSpec *spec, const char *name,
                                  size_t width)
{
    size_t bytes = 0u;

    if (spec == NULL || name == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (width == 0u) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (sne_check_mul_overflow(width, sizeof(float), &bytes) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }
    memset(spec, 0, sizeof(*spec));
    native_copy_name(spec->name, name);
    spec->dtype = SNE_DTYPE_F32;
    spec->rank = 2u;
    spec->dims[0] = 1;
    spec->dims[1] = (int64_t)width;
    spec->elem_count = width;
    spec->byte_size = bytes;
    return SNE_OK;
}

static SneStatus native_load(void *self, const char *path, SneModelInfo *out_info)
{
    NativeContext *ctx = (NativeContext *)self;
    SneStatus status;
    size_t input_width;
    size_t output_width;
    size_t need;

    if (ctx == NULL || path == NULL || out_info == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    native_release(ctx);
    status = sne_network_load(path, &ctx->network);
    if (status != SNE_OK) {
        memset(&ctx->network, 0, sizeof(ctx->network));
        return status;
    }
    ctx->loaded = 1;
    if (ctx->network.num_layers == 0u || ctx->network.layers == NULL) {
        native_release(ctx);
        return SNE_ERR_INVALID_FORMAT;
    }
    input_width = ctx->network.layers[0].input_size;
    output_width = ctx->network.layers[ctx->network.num_layers - 1u].output_size;
    need = (input_width > output_width) ? input_width : output_width;
    ctx->scratch = (sne_real *)sne_alloc(need, sizeof(sne_real), &status);
    if (ctx->scratch == NULL || status != SNE_OK) {
        native_release(ctx);
        return SNE_ERR_ALLOC_FAILED;
    }
    ctx->scratch_len = need;

    memset(out_info, 0, sizeof(*out_info));
    out_info->backend = SNE_BACKEND_NATIVE;
    out_info->abi_version = SNE_ADAPTER_ABI_VERSION;
    out_info->input_count = 1u;
    out_info->output_count = 1u;
    out_info->parameter_count = sne_network_param_count(&ctx->network);
    status = native_fill_spec(&out_info->inputs[0], "input", input_width);
    if (status != SNE_OK) {
        native_release(ctx);
        return status;
    }
    status = native_fill_spec(&out_info->outputs[0], "output", output_width);
    if (status != SNE_OK) {
        native_release(ctx);
        return status;
    }
    return SNE_OK;
}

static SneStatus native_run(void *self, const float *input, size_t input_len,
                            float *output, size_t output_len)
{
    NativeContext *ctx = (NativeContext *)self;
    SneStatus status;
    const sne_real *values = NULL;
    size_t count = 0u;
    size_t i;

    if (ctx == NULL || input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (ctx->loaded == 0 || ctx->scratch == NULL) {
        return SNE_ERR_INVALID_ARG;
    }
    if (input_len > ctx->scratch_len) {
        return SNE_ERR_OUT_OF_RANGE;
    }
    for (i = 0u; i < input_len; ++i) {
        ctx->scratch[i] = (sne_real)input[i];
    }
    status = sne_network_forward(&ctx->network, ctx->scratch, input_len);
    if (status != SNE_OK) {
        return status;
    }
    status = sne_network_output(&ctx->network, &values, &count);
    if (status != SNE_OK) {
        return status;
    }
    if (values == NULL || count != output_len) {
        return SNE_ERR_OUT_OF_RANGE;
    }
    for (i = 0u; i < count; ++i) {
        output[i] = (float)values[i];
    }
    return SNE_OK;
}

static void native_unload(void *self)
{
    native_release((NativeContext *)self);
}

static const char *native_backend_name(const void *self)
{
    (void)self;
    return "native";
}

static const SneAdapterOps g_native_ops = {
    sizeof(NativeContext),
    native_load,
    native_run,
    native_unload,
    native_backend_name,
    NULL
};

const SneAdapterOps *sne_backend_native_ops(void)
{
    return &g_native_ops;
}

SneStatus sne_backend_native_register(void)
{
    return sne_adapter_register(SNE_BACKEND_NATIVE, &g_native_ops);
}
