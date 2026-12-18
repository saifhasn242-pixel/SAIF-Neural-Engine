#include "ai/backend_onnx.h"

#include <string.h>

#include "platform/sne_dynlib.h"

#if defined(SNE_WITH_ONNX)
#error "SNE_WITH_ONNX is defined but the ONNX Runtime body lands in Stage 6.7"
#endif

/*
 * A function pointer and an object pointer are different types in ISO C, so
 * the conversion goes through a union instead of a cast.
 */
typedef union SneEntryCast {
    void *object;
    const SneOnnxApiBase *(SNE_ONNX_CALL *entry)(void);
} SneEntryCast;

static const SneOnnxApiBase *g_api_base  = NULL;
static void                  *g_library   = NULL;
static int                    g_loaded    = 0;
static SneOnnxLoadStep        g_last_step = SNE_ONNX_STEP_NONE;

int sne_backend_onnx_compiled(void)
{
    return 0;
}

const SneAdapterOps *sne_backend_onnx_ops(void)
{
    return NULL;
}

SneStatus sne_backend_onnx_register(void)
{
    return SNE_ERR_INVALID_ARG;
}

int sne_backend_onnx_bound(void)
{
    return (g_api_base != NULL) ? 1 : 0;
}

SneStatus sne_backend_onnx_bind(const SneOnnxApiBase *api_base)
{
    if (api_base == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (api_base->get_api == NULL || api_base->get_version_string == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    g_api_base = api_base;
    return SNE_OK;
}

void sne_backend_onnx_unbind(void)
{
    g_api_base = NULL;
}

SneStatus sne_backend_onnx_version(char *out_version, size_t out_size)
{
    const char *text;
    size_t      length;

    if (out_version == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (out_size == 0u) {
        return SNE_ERR_INVALID_ARG;
    }
    out_version[0] = '\0';

    if (g_api_base == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    text = g_api_base->get_version_string();
    if (text == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    length = strlen(text);
    if (length + 1u > out_size) {
        return SNE_ERR_OVERFLOW;
    }

    memcpy(out_version, text, length + 1u);
    return SNE_OK;
}

SneOnnxLoadStep sne_backend_onnx_last_step(void)
{
    return g_last_step;
}

const char *sne_backend_onnx_step_name(SneOnnxLoadStep step)
{
    switch (step) {
    case SNE_ONNX_STEP_NONE:
        return "none";
    case SNE_ONNX_STEP_OPEN:
        return "open";
    case SNE_ONNX_STEP_SYMBOL:
        return "symbol";
    case SNE_ONNX_STEP_ENTRY:
        return "entry";
    case SNE_ONNX_STEP_BIND:
        return "bind";
    default:
        break;
    }

    return "unknown";
}

int sne_backend_onnx_runtime_loaded(void)
{
    return g_loaded;
}

SneStatus sne_backend_onnx_load_runtime_from(const char *path)
{
    SneEntryCast           cast;
    void                  *handle = NULL;
    void                  *symbol = NULL;
    const SneOnnxApiBase  *api_base;
    SneStatus              status;

    g_last_step = SNE_ONNX_STEP_NONE;

    if (path == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (g_loaded != 0) {
        return SNE_OK;
    }

    status = sne_dynlib_open(path, &handle);
    if (status != SNE_OK) {
        g_last_step = SNE_ONNX_STEP_OPEN;
        return status;
    }

    status = sne_dynlib_symbol(handle, SNE_ONNX_ENTRY_POINT, &symbol);
    if (status != SNE_OK) {
        g_last_step = SNE_ONNX_STEP_SYMBOL;
        sne_dynlib_close(handle);
        return status;
    }

    cast.object = symbol;
    api_base = cast.entry();
    if (api_base == NULL) {
        g_last_step = SNE_ONNX_STEP_ENTRY;
        sne_dynlib_close(handle);
        return SNE_ERR_INVALID_FORMAT;
    }

    status = sne_backend_onnx_bind(api_base);
    if (status != SNE_OK) {
        g_last_step = SNE_ONNX_STEP_BIND;
        sne_dynlib_close(handle);
        return status;
    }

    g_library = handle;
    g_loaded = 1;
    return SNE_OK;
}

SneStatus sne_backend_onnx_load_runtime(void)
{
    return sne_backend_onnx_load_runtime_from(SNE_ONNX_LIBRARY_NAME);
}

void sne_backend_onnx_unload_runtime(void)
{
    sne_backend_onnx_unbind();

    if (g_library != NULL) {
        sne_dynlib_close(g_library);
        g_library = NULL;
    }

    g_loaded = 0;
    g_last_step = SNE_ONNX_STEP_NONE;
}
