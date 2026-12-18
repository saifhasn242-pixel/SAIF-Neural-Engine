#include "ai/backend_onnx.h"

#include <string.h>

#include "platform/sne_dynlib.h"

#if defined(SNE_WITH_ONNX) && !SNE_ONNX_HEADER_AVAILABLE
#error "SNE_WITH_ONNX needs onnxruntime_c_api.h on the include path"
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
static const void            *g_api_table = NULL;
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
    g_api_base  = NULL;
    g_api_table = NULL;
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
    case SNE_ONNX_STEP_API:
        return "api";
    default:
        break;
    }

    return "unknown";
}

int sne_backend_onnx_runtime_loaded(void)
{
    return g_loaded;
}

/*
 * Stage 6.8 - the table on the load path.
 *
 * The order is open, symbol, entry, bind, api. The api step runs only when
 * the header was visible at build time, because without the header there is
 * no version to ask for and no type to point at. A failure at any step
 * closes the handle and leaves the seam unbound, so the engine never holds
 * a half loaded runtime.
 */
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

#if SNE_ONNX_HEADER_AVAILABLE
    status = sne_backend_onnx_resolve_api();
    if (status != SNE_OK) {
        g_last_step = SNE_ONNX_STEP_API;
        sne_backend_onnx_unbind();
        sne_dynlib_close(handle);
        return status;
    }
#endif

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

/*
 * Stage 6.7 - the header probe.
 *
 * The three probes below report what the build saw. They are constant for a
 * given binary, so they are safe to call before anything is loaded and after
 * everything is unloaded.
 */
int sne_backend_onnx_header_available(void)
{
    return SNE_ONNX_HEADER_AVAILABLE;
}

uint32_t sne_backend_onnx_api_version(void)
{
    return SNE_ONNX_API_VERSION;
}

const void *sne_backend_onnx_api_table(void)
{
    return g_api_table;
}

/*
 * Without the header there is no OrtApi type to point at and no version to
 * ask for, so the call refuses before it touches the seam. With the header
 * it asks the bound OrtApiBase for the table and keeps it only when the
 * runtime actually returns one.
 *
 * Stage 6.8 drops the SNE_WITH_ONNX condition from this guard. The header
 * is the real requirement: a build that adds the include directory can ask
 * for the table without also defining the compile switch, and a build with
 * the switch but no header is already a hard error above.
 */
SneStatus sne_backend_onnx_resolve_api(void)
{
#if SNE_ONNX_HEADER_AVAILABLE
    const void *table;

    if (g_api_base == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    table = g_api_base->get_api(SNE_ONNX_API_VERSION);
    if (table == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    g_api_table = table;
    return SNE_OK;
#else
    return SNE_ERR_INVALID_ARG;
#endif
}
