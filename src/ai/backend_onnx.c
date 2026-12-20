#include "ai/backend_onnx.h"

#include <stdio.h>
#include <string.h>

#include "core/sne_memory.h"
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

#if SNE_ONNX_HEADER_AVAILABLE
static OrtEnv     *g_env     = NULL;
static OrtSession *g_session = NULL;

/*
 * The table is kept as const void * so this header does not have to name
 * OrtApi, and it is cast back here. The cast is safe because the only
 * writer is sne_backend_onnx_resolve_api, which stores exactly the pointer
 * that get_api returned.
 */
static const OrtApi *onnx_api(void)
{
    return (const OrtApi *)g_api_table;
}
#endif

int sne_backend_onnx_compiled(void)
{
    return 0;
}

/*
 * Stage 6.12 - the table.
 *
 * The four calls below are declared here and defined at the end of the
 * file, after the free functions they wrap. The table itself has to sit
 * above sne_backend_onnx_ops because that function returns its address.
 */
#if SNE_ONNX_HEADER_AVAILABLE
static SneStatus onnx_ops_load(void *self, const char *path, SneModelInfo *out_info);
static SneStatus onnx_ops_run(void *self, const float *input, size_t input_len,
                              float *output, size_t output_len);
static SneStatus onnx_ops_run_spec(void *self, const SneTensorSpec *input_spec,
                                   const void *input, const SneTensorSpec *output_spec,
                                   void *output);
static void      onnx_ops_unload(void *self);
static const char *onnx_ops_name(const void *self);

static const SneAdapterOps g_onnx_ops = {
    0u,
    onnx_ops_load,
    onnx_ops_run,
    onnx_ops_unload,
    onnx_ops_name,
    onnx_ops_run_spec
};
#endif

const SneAdapterOps *sne_backend_onnx_ops(void)
{
#if SNE_ONNX_HEADER_AVAILABLE
    return &g_onnx_ops;
#else
    return NULL;
#endif
}

SneStatus sne_backend_onnx_register(void)
{
#if SNE_ONNX_HEADER_AVAILABLE
    return sne_adapter_register(SNE_BACKEND_ONNXRUNTIME, &g_onnx_ops);
#else
    return SNE_ERR_INVALID_ARG;
#endif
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
    case SNE_ONNX_STEP_ENV:
        return "env";
    case SNE_ONNX_STEP_SESSION:
        return "session";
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

/*
 * Stage 6.9 - the release order.
 *
 * ReleaseSession and ReleaseEnv are function pointers inside the library, so
 * they have to run while the handle is still open and while the table is
 * still resolved. The session goes first because it holds a reference to the
 * environment, then the environment, then the seam, then the handle.
 */
void sne_backend_onnx_unload_runtime(void)
{
    sne_backend_onnx_release_session();
    sne_backend_onnx_release_env();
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

/*
 * Stage 6.9 - the environment and the session.
 *
 * Everything below runs only in a build that saw the header. The default
 * build keeps the same three answers it gave in Stage 6.8: no environment,
 * no session, and SNE_ERR_INVALID_ARG from every call that would need the
 * table.
 */
int sne_backend_onnx_env_ready(void)
{
#if SNE_ONNX_HEADER_AVAILABLE
    return (g_env != NULL) ? 1 : 0;
#else
    return 0;
#endif
}

int sne_backend_onnx_session_ready(void)
{
#if SNE_ONNX_HEADER_AVAILABLE
    return (g_session != NULL) ? 1 : 0;
#else
    return 0;
#endif
}

SneStatus sne_backend_onnx_create_env(void)
{
#if SNE_ONNX_HEADER_AVAILABLE
    const OrtApi *api = onnx_api();
    OrtStatus    *ort_status;
    OrtEnv       *env = NULL;

    if (api == NULL) {
        return SNE_ERR_INVALID_ARG;
    }
    if (g_env != NULL) {
        return SNE_OK;
    }

    ort_status = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "sne", &env);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        return SNE_ERR_INVALID_FORMAT;
    }
    if (env == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    g_env = env;
    return SNE_OK;
#else
    return SNE_ERR_INVALID_ARG;
#endif
}

#if SNE_ONNX_HEADER_AVAILABLE
/*
 * A model file is read whole because CreateSessionFromArray takes bytes and
 * a length. The cap keeps a wrong path from turning into a huge allocation,
 * and the size is checked before sne_alloc is called, so the multiplication
 * cannot overflow.
 */
#define SNE_ONNX_MAX_MODEL_BYTES ((size_t)512u * 1024u * 1024u)

static SneStatus onnx_read_model(const char *path, unsigned char **out_data, size_t *out_size)
{
    FILE          *file;
    long           length;
    size_t         size;
    size_t         read_count;
    unsigned char *data;
    SneStatus      status;

    if (path == NULL || out_data == NULL || out_size == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_data = NULL;
    *out_size = 0u;

    file = fopen(path, "rb");
    if (file == NULL) {
        return SNE_ERR_FILE_IO;
    }

    if (fseek(file, 0L, SEEK_END) != 0) {
        fclose(file);
        return SNE_ERR_FILE_IO;
    }

    length = ftell(file);
    if (length <= 0L) {
        fclose(file);
        return SNE_ERR_INVALID_FORMAT;
    }
    if ((size_t)length > SNE_ONNX_MAX_MODEL_BYTES) {
        fclose(file);
        return SNE_ERR_OVERFLOW;
    }
    if (fseek(file, 0L, SEEK_SET) != 0) {
        fclose(file);
        return SNE_ERR_FILE_IO;
    }

    size = (size_t)length;
    data = (unsigned char *)sne_alloc(size, 1u, &status);
    if (data == NULL) {
        fclose(file);
        return status;
    }

    read_count = fread(data, 1u, size, file);
    fclose(file);

    if (read_count != size) {
        SNE_SAFE_FREE(data);
        return SNE_ERR_FILE_IO;
    }

    *out_data = data;
    *out_size = size;
    return SNE_OK;
}
#endif

SneStatus sne_backend_onnx_create_session(const char *model_path)
{
    if (model_path == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (model_path[0] == '\0') {
        return SNE_ERR_INVALID_ARG;
    }

#if SNE_ONNX_HEADER_AVAILABLE
    const OrtApi      *api = onnx_api();
    OrtStatus         *ort_status;
    OrtSessionOptions *options = NULL;
    OrtSession        *session = NULL;
    unsigned char     *model_data = NULL;
    size_t             model_size = 0u;
    SneStatus          status;

    if (api == NULL || g_env == NULL) {
        return SNE_ERR_INVALID_ARG;
    }
    if (g_session != NULL) {
        return SNE_OK;
    }

    status = onnx_read_model(model_path, &model_data, &model_size);
    if (status != SNE_OK) {
        return status;
    }

    ort_status = api->CreateSessionOptions(&options);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        SNE_SAFE_FREE(model_data);
        return SNE_ERR_INVALID_FORMAT;
    }
    if (options == NULL) {
        SNE_SAFE_FREE(model_data);
        return SNE_ERR_INVALID_FORMAT;
    }

    ort_status = api->SetIntraOpNumThreads(options, 1);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        api->ReleaseSessionOptions(options);
        SNE_SAFE_FREE(model_data);
        return SNE_ERR_INVALID_FORMAT;
    }

    ort_status = api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_BASIC);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        api->ReleaseSessionOptions(options);
        SNE_SAFE_FREE(model_data);
        return SNE_ERR_INVALID_FORMAT;
    }

    /*
     * The runtime copies the model into the session, so the buffer is freed
     * as soon as the call returns, whether it succeeded or not.
     */
    ort_status = api->CreateSessionFromArray(g_env, model_data, model_size, options, &session);
    api->ReleaseSessionOptions(options);
    SNE_SAFE_FREE(model_data);

    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        return SNE_ERR_INVALID_FORMAT;
    }
    if (session == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    g_session = session;
    return SNE_OK;
#else
    return SNE_ERR_INVALID_ARG;
#endif
}

void sne_backend_onnx_release_session(void)
{
#if SNE_ONNX_HEADER_AVAILABLE
    const OrtApi *api = onnx_api();

    if (g_session != NULL && api != NULL) {
        api->ReleaseSession(g_session);
    }
    g_session = NULL;
#endif
}

void sne_backend_onnx_release_env(void)
{
#if SNE_ONNX_HEADER_AVAILABLE
    const OrtApi *api = onnx_api();

    if (g_env != NULL && api != NULL) {
        api->ReleaseEnv(g_env);
    }
    g_env = NULL;
#endif
}

/*
 * Stage 6.10 - the shape of the model.
 *
 * The counts and the names are read through the same table the session was
 * built with, so they sit behind SNE_ONNX_HEADER_AVAILABLE like everything
 * else below Stage 6.9. The default build answers SNE_ERR_INVALID_ARG and
 * writes nothing but zero, which is the same answer it gives for the
 * environment and the session.
 */

#if SNE_ONNX_HEADER_AVAILABLE
/*
 * The name belongs to the runtime allocator, so it is copied into the caller
 * buffer and only the caller buffer is written. A short buffer reports
 * SNE_ERR_OVERFLOW and is left empty, exactly like sne_backend_onnx_version,
 * so a caller can retry with a larger buffer without clearing it first.
 */
static SneStatus onnx_copy_name(char *out_name, size_t out_size, const char *name)
{
    size_t length;

    length = strlen(name);
    if (length + 1u > out_size) {
        return SNE_ERR_OVERFLOW;
    }

    memcpy(out_name, name, length + 1u);
    return SNE_OK;
}
#endif

SneStatus sne_backend_onnx_session_input_count(size_t *out_count)
{
    if (out_count == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_count = 0u;

#if SNE_ONNX_HEADER_AVAILABLE
    {
        const OrtApi *api = onnx_api();
        OrtStatus    *ort_status;
        size_t        count = 0u;

        if (api == NULL || g_session == NULL) {
            return SNE_ERR_INVALID_ARG;
        }

        ort_status = api->SessionGetInputCount(g_session, &count);
        if (ort_status != NULL) {
            api->ReleaseStatus(ort_status);
            return SNE_ERR_INVALID_FORMAT;
        }

        *out_count = count;
        return SNE_OK;
    }
#else
    return SNE_ERR_INVALID_ARG;
#endif
}

SneStatus sne_backend_onnx_session_output_count(size_t *out_count)
{
    if (out_count == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_count = 0u;

#if SNE_ONNX_HEADER_AVAILABLE
    {
        const OrtApi *api = onnx_api();
        OrtStatus    *ort_status;
        size_t        count = 0u;

        if (api == NULL || g_session == NULL) {
            return SNE_ERR_INVALID_ARG;
        }

        ort_status = api->SessionGetOutputCount(g_session, &count);
        if (ort_status != NULL) {
            api->ReleaseStatus(ort_status);
            return SNE_ERR_INVALID_FORMAT;
        }

        *out_count = count;
        return SNE_OK;
    }
#else
    return SNE_ERR_INVALID_ARG;
#endif
}

SneStatus sne_backend_onnx_session_input_name(size_t index, char *out_name, size_t out_size)
{
    if (out_name == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (out_size == 0u) {
        return SNE_ERR_INVALID_ARG;
    }
    out_name[0] = '\0';

#if SNE_ONNX_HEADER_AVAILABLE
    {
        const OrtApi *api = onnx_api();
        OrtAllocator *allocator = NULL;
        OrtStatus    *ort_status;
        char         *name = NULL;
        size_t        count = 0u;
        SneStatus     status;

        if (api == NULL || g_session == NULL) {
            return SNE_ERR_INVALID_ARG;
        }

        status = sne_backend_onnx_session_input_count(&count);
        if (status != SNE_OK) {
            return status;
        }
        if (index >= count) {
            return SNE_ERR_INVALID_ARG;
        }

        ort_status = api->GetAllocatorWithDefaultOptions(&allocator);
        if (ort_status != NULL) {
            api->ReleaseStatus(ort_status);
            return SNE_ERR_INVALID_FORMAT;
        }
        if (allocator == NULL) {
            return SNE_ERR_INVALID_FORMAT;
        }

        /*
         * SessionGetInputName is the only name call in the vendored header
         * and it is marked deprecated there. The warning is silenced for
         * this one call and not for the whole translation unit.
         */
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        ort_status = api->SessionGetInputName(g_session, index, allocator, &name);
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

        if (ort_status != NULL) {
            api->ReleaseStatus(ort_status);
            return SNE_ERR_INVALID_FORMAT;
        }
        if (name == NULL) {
            return SNE_ERR_INVALID_FORMAT;
        }

        status = onnx_copy_name(out_name, out_size, name);
        allocator->Free(allocator, name);
        return status;
    }
#else
    (void)index;
    return SNE_ERR_INVALID_ARG;
#endif
}

SneStatus sne_backend_onnx_session_output_name(size_t index, char *out_name, size_t out_size)
{
    if (out_name == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (out_size == 0u) {
        return SNE_ERR_INVALID_ARG;
    }
    out_name[0] = '\0';

#if SNE_ONNX_HEADER_AVAILABLE
    {
        const OrtApi *api = onnx_api();
        OrtAllocator *allocator = NULL;
        OrtStatus    *ort_status;
        char         *name = NULL;
        size_t        count = 0u;
        SneStatus     status;

        if (api == NULL || g_session == NULL) {
            return SNE_ERR_INVALID_ARG;
        }

        status = sne_backend_onnx_session_output_count(&count);
        if (status != SNE_OK) {
            return status;
        }
        if (index >= count) {
            return SNE_ERR_INVALID_ARG;
        }

        ort_status = api->GetAllocatorWithDefaultOptions(&allocator);
        if (ort_status != NULL) {
            api->ReleaseStatus(ort_status);
            return SNE_ERR_INVALID_FORMAT;
        }
        if (allocator == NULL) {
            return SNE_ERR_INVALID_FORMAT;
        }

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        ort_status = api->SessionGetOutputName(g_session, index, allocator, &name);
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

        if (ort_status != NULL) {
            api->ReleaseStatus(ort_status);
            return SNE_ERR_INVALID_FORMAT;
        }
        if (name == NULL) {
            return SNE_ERR_INVALID_FORMAT;
        }

        status = onnx_copy_name(out_name, out_size, name);
        allocator->Free(allocator, name);
        return status;
    }
#else
    (void)index;
    return SNE_ERR_INVALID_ARG;
#endif
}

/*
 * Stage 6.11 - the run.
 *
 * The shape is read from the session and not assumed, so a model whose
 * input is [1,2] and a model whose input is [3,4,5] both work. The rank is
 * capped at SNE_ONNX_MAX_RANK because the dimensions are copied into a
 * fixed array on the stack: a graph that declares more axes than that is
 * refused with SNE_ERR_OVERFLOW instead of writing past the array.
 */

#if SNE_ONNX_HEADER_AVAILABLE
#define SNE_ONNX_MAX_RANK ((size_t)8u)
#define SNE_ONNX_MAX_NAME ((size_t)128u)

/*
 * Stage 6.14 - the width of a declared element type.
 *
 * One table for the load probe and the run path, so a type accepted at load
 * cannot be rejected at run, and the width used to size a buffer is the
 * width the model info reported. The width itself comes from the public
 * table in sne_adapter_dtype_size, so there is one number per type in the
 * whole engine. Both out pointers are optional.
 */
static SneStatus onnx_element_width(ONNXTensorElementDataType onnx_type,
                                    SneDataType *out_dtype, size_t *out_unit)
{
    SneDataType dtype;

    switch (onnx_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        dtype = SNE_DTYPE_F32;
        break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        dtype = SNE_DTYPE_I64;
        break;
    default:
        return SNE_ERR_INVALID_FORMAT;
    }

    if (out_dtype != NULL) {
        *out_dtype = dtype;
    }
    if (out_unit != NULL) {
        *out_unit = sne_adapter_dtype_size(dtype);
    }
    return SNE_OK;
}

/*
 * CastTypeInfoToTensorInfo returns a borrowed pointer. It is owned by the
 * OrtTypeInfo and dies with it, so ReleaseTypeInfo is the only release here
 * and the tensor info is never freed on its own.
 *
 * Stage 6.13 adds the element type. The graph declares its own type and the
 * declaration is read here, next to the dimensions, so the caller gets the
 * shape and the type from one probe and cannot pair a shape with a stale
 * type. out_type is optional: a caller that only needs the shape passes
 * NULL and pays nothing.
 */
static SneStatus onnx_tensor_shape(int is_input, size_t index, int64_t *dims,
                                   size_t dims_capacity, size_t *out_rank,
                                   size_t *out_elements,
                                   ONNXTensorElementDataType *out_type)
{
    const OrtApi *api = onnx_api();
    OrtTypeInfo  *type_info = NULL;
    const OrtTensorTypeAndShapeInfo *tensor_info = NULL;
    OrtStatus    *ort_status;
    ONNXTensorElementDataType onnx_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t        rank = 0u;
    size_t        elements = 0u;

    if (dims == NULL || out_rank == NULL || out_elements == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_rank = 0u;
    *out_elements = 0u;
    if (out_type != NULL) {
        *out_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    }
    if (dims_capacity == 0u) {
        return SNE_ERR_INVALID_ARG;
    }
    if (api == NULL || g_session == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    ort_status = (is_input != 0)
        ? api->SessionGetInputTypeInfo(g_session, index, &type_info)
        : api->SessionGetOutputTypeInfo(g_session, index, &type_info);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        return SNE_ERR_INVALID_FORMAT;
    }
    if (type_info == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    ort_status = api->CastTypeInfoToTensorInfo(type_info, &tensor_info);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        api->ReleaseTypeInfo(type_info);
        return SNE_ERR_INVALID_FORMAT;
    }
    if (tensor_info == NULL) {
        api->ReleaseTypeInfo(type_info);
        return SNE_ERR_INVALID_FORMAT;
    }

    ort_status = api->GetDimensionsCount(tensor_info, &rank);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        api->ReleaseTypeInfo(type_info);
        return SNE_ERR_INVALID_FORMAT;
    }
    if (rank == 0u || rank > dims_capacity) {
        api->ReleaseTypeInfo(type_info);
        return SNE_ERR_OVERFLOW;
    }

    ort_status = api->GetDimensions(tensor_info, dims, rank);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        api->ReleaseTypeInfo(type_info);
        return SNE_ERR_INVALID_FORMAT;
    }

    ort_status = api->GetTensorShapeElementCount(tensor_info, &elements);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        api->ReleaseTypeInfo(type_info);
        return SNE_ERR_INVALID_FORMAT;
    }

    ort_status = api->GetTensorElementType(tensor_info, &onnx_type);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        api->ReleaseTypeInfo(type_info);
        return SNE_ERR_INVALID_FORMAT;
    }

    api->ReleaseTypeInfo(type_info);

    if (elements == 0u) {
        return SNE_ERR_INVALID_FORMAT;
    }

    *out_rank = rank;
    *out_elements = elements;
    if (out_type != NULL) {
        *out_type = onnx_type;
    }
    return SNE_OK;
}

/*
 * Stage 6.15 - the byte core.
 *
 * Both run paths end here. The float path turns its element counts into
 * bytes with the width of SNE_DTYPE_F32 and asks for that type; the typed
 * path passes the byte sizes and the type it read from the specs. The core
 * reads the declaration once, so the two paths cannot disagree about the
 * width of an element.
 *
 * required_type pins the element type when the caller already knows it.
 * ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED means the caller does not care,
 * and the core then only requires that the input and the output agree,
 * because the engine carries one type through a run.
 */
static SneStatus onnx_run_core(const void *input, size_t input_bytes,
                               void *output, size_t output_bytes,
                               ONNXTensorElementDataType required_type,
                               size_t *out_elements)
{
    const OrtApi *api = onnx_api();
    OrtMemoryInfo *memory_info = NULL;
    OrtValue      *input_value = NULL;
    OrtValue      *output_value = NULL;
    OrtTensorTypeAndShapeInfo *output_info = NULL;
    OrtStatus     *ort_status;
    const char    *input_names[1];
    const char    *output_names[1];
    const OrtValue *inputs[1];
    OrtValue      *outputs[1];
    char           input_name[SNE_ONNX_MAX_NAME];
    char           output_name[SNE_ONNX_MAX_NAME];
    int64_t        input_dims[SNE_ONNX_MAX_RANK];
    int64_t        output_dims[SNE_ONNX_MAX_RANK];
    size_t         input_rank = 0u;
    size_t         output_rank = 0u;
    size_t         input_elements = 0u;
    size_t         output_elements = 0u;
    size_t         produced = 0u;
    size_t         input_unit = 0u;
    size_t         output_unit = 0u;
    size_t         input_declared = 0u;
    size_t         output_declared = 0u;
    ONNXTensorElementDataType input_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    ONNXTensorElementDataType output_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    ONNXTensorElementDataType produced_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    int            is_tensor = 0;
    void          *raw = NULL;
    SneStatus      status;

    if (out_elements == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_elements = 0u;

    if (input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (input_bytes == 0u || output_bytes == 0u) {
        return SNE_ERR_INVALID_ARG;
    }
    if (api == NULL || g_session == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    status = onnx_tensor_shape(1, 0u, input_dims, SNE_ONNX_MAX_RANK,
                               &input_rank, &input_elements, &input_type);
    if (status != SNE_OK) {
        return status;
    }
    status = onnx_tensor_shape(0, 0u, output_dims, SNE_ONNX_MAX_RANK,
                               &output_rank, &output_elements, &output_type);
    if (status != SNE_OK) {
        return status;
    }

    /*
     * The declared type is checked before any buffer is measured, so a
     * graph the engine cannot carry is refused for the right reason and
     * not because its byte size happened to look wrong.
     */
    if (required_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED &&
        (input_type != required_type || output_type != required_type)) {
        return SNE_ERR_INVALID_FORMAT;
    }
    if (input_type != output_type) {
        return SNE_ERR_INVALID_FORMAT;
    }

    status = onnx_element_width(input_type, NULL, &input_unit);
    if (status != SNE_OK) {
        return status;
    }
    status = onnx_element_width(output_type, NULL, &output_unit);
    if (status != SNE_OK) {
        return status;
    }

    if (sne_check_mul_overflow(input_elements, input_unit, &input_declared) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }
    if (sne_check_mul_overflow(output_elements, output_unit, &output_declared) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    /*
     * The byte size the caller handed over is compared with the byte size
     * the graph declares. An int64 graph read through a float buffer is
     * refused here, because eight bytes per element never equals four.
     */
    if (input_bytes != input_declared) {
        return SNE_ERR_INVALID_ARG;
    }
    if (output_bytes < output_declared) {
        return SNE_ERR_OVERFLOW;
    }

    status = sne_backend_onnx_session_input_name(0u, input_name, sizeof input_name);
    if (status != SNE_OK) {
        return status;
    }
    status = sne_backend_onnx_session_output_name(0u, output_name, sizeof output_name);
    if (status != SNE_OK) {
        return status;
    }

    ort_status = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory_info);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        return SNE_ERR_INVALID_FORMAT;
    }
    if (memory_info == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    ort_status = api->CreateTensorWithDataAsOrtValue(memory_info, (void *)input,
                                                    input_declared, input_dims, input_rank,
                                                    input_type,
                                                    &input_value);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }
    if (input_value == NULL) {
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }

    input_names[0]  = input_name;
    output_names[0] = output_name;
    inputs[0]       = input_value;
    outputs[0]      = NULL;

    ort_status = api->Run(g_session, NULL, input_names, inputs, 1u,
                          output_names, 1u, outputs);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }

    output_value = outputs[0];
    if (output_value == NULL) {
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }

    ort_status = api->IsTensor(output_value, &is_tensor);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }
    if (is_tensor == 0) {
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }

    ort_status = api->GetTensorTypeAndShape(output_value, &output_info);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }
    if (output_info == NULL) {
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }

    ort_status = api->GetTensorShapeElementCount(output_info, &produced);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }

    ort_status = api->GetTensorElementType(output_info, &produced_type);
    api->ReleaseTensorTypeAndShapeInfo(output_info);
    output_info = NULL;
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }
    if (produced_type != output_type) {
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }
    if (produced != output_elements) {
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }

    ort_status = api->GetTensorMutableData(output_value, &raw);
    if (ort_status != NULL) {
        api->ReleaseStatus(ort_status);
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }
    if (raw == NULL) {
        status = SNE_ERR_INVALID_FORMAT;
        goto done;
    }

    memcpy(output, raw, output_declared);
    *out_elements = produced;
    status = SNE_OK;

done:
    if (output_info != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(output_info);
    }
    if (output_value != NULL) {
        api->ReleaseValue(output_value);
    }
    if (input_value != NULL) {
        api->ReleaseValue(input_value);
    }
    if (memory_info != NULL) {
        api->ReleaseMemoryInfo(memory_info);
    }
    return status;
}
#endif

/*
 * Stage 6.11 - the run, kept as the float entry.
 *
 * Stage 6.15 moves the body into onnx_run_core and leaves this function as
 * the float face of it: the element counts become byte sizes with the width
 * of SNE_DTYPE_F32, and the core is asked for that type. A graph that
 * declares anything else is refused by the core, so the float entry cannot
 * be used to read an int64 graph through a float buffer.
 */
SneStatus sne_backend_onnx_run(const float *input, size_t input_length,
                               float *output, size_t output_capacity,
                               size_t *out_length)
{
    if (out_length == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_length = 0u;

    if (input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (input_length == 0u || output_capacity == 0u) {
        return SNE_ERR_INVALID_ARG;
    }

#if SNE_ONNX_HEADER_AVAILABLE
    {
        size_t unit = sne_adapter_dtype_size(SNE_DTYPE_F32);
        size_t input_bytes = 0u;
        size_t output_bytes = 0u;

        if (sne_check_mul_overflow(input_length, unit, &input_bytes) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }
        if (sne_check_mul_overflow(output_capacity, unit, &output_bytes) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }

        return onnx_run_core(input, input_bytes, output, output_bytes,
                             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, out_length);
    }
#else
    return SNE_ERR_INVALID_ARG;
#endif
}

/*
 * Stage 6.12 - the table, continued.
 *
 * The four calls below are the only place where the generic adapter meets
 * the ONNX specific code. Everything above stays reachable on its own, so
 * the Stage 6.11 tests still drive the free function directly and this
 * stage adds a second path over the same work.
 */

#if SNE_ONNX_HEADER_AVAILABLE
/*
 * Stage 6.13 - the element type of a tensor.
 *
 * The graph declares its own element type, so the width is read from the
 * declaration instead of being assumed to be float. Only the two types the
 * engine can carry through a float buffer are accepted here; anything else
 * is refused rather than silently reinterpreted, because a byte size that
 * does not match the buffer would make every later bounds check wrong.
 *
 * The multiplication goes through sne_check_mul_overflow, so a declared
 * element count that cannot be multiplied by the width is refused with
 * SNE_ERR_OVERFLOW instead of wrapping into a small byte size.
 *
 * Stage 6.14 routes the type through onnx_element_width, so the load probe
 * and the run path share one table and one width per type.
 */
static SneStatus onnx_fill_spec_dtype(ONNXTensorElementDataType onnx_type,
                                      size_t elements, SneTensorSpec *spec)
{
    size_t unit = 0u;

    if (spec == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (onnx_element_width(onnx_type, &spec->dtype, &unit) != SNE_OK) {
        return SNE_ERR_INVALID_FORMAT;
    }

    if (sne_check_mul_overflow(elements, unit, &spec->byte_size) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    return SNE_OK;
}

/*
 * Every rule sne_adapter_check_info enforces is enforced here first. The
 * adapter runs its own check after load returns, and a failure there would
 * leave a live session behind a model the adapter refuses to mark loaded,
 * because sne_adapter_load does not unload on a check failure. Refusing
 * here means the adapter's check can only ever agree.
 */
static SneStatus onnx_fill_spec(int is_input, size_t index, SneTensorSpec *spec)
{
    int64_t  dims[SNE_ONNX_MAX_RANK];
    ONNXTensorElementDataType onnx_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t   rank = 0u;
    size_t   elements = 0u;
    size_t   i;
    size_t   length;
    char     name[SNE_ONNX_MAX_NAME];
    SneStatus status;

    if (spec == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    memset(spec, 0, sizeof(*spec));

    status = onnx_tensor_shape(is_input, index, dims, SNE_ONNX_MAX_RANK,
                               &rank, &elements, &onnx_type);
    if (status != SNE_OK) {
        return status;
    }
    if (rank > (size_t)SNE_ADAPTER_MAX_DIMS) {
        return SNE_ERR_OVERFLOW;
    }
    if (elements > (SIZE_MAX / sizeof(float))) {
        return SNE_ERR_OVERFLOW;
    }

    status = (is_input != 0)
        ? sne_backend_onnx_session_input_name(index, name, sizeof name)
        : sne_backend_onnx_session_output_name(index, name, sizeof name);
    if (status != SNE_OK) {
        return status;
    }

    length = strlen(name);
    if (length + 1u > (size_t)SNE_ADAPTER_NAME_MAX) {
        return SNE_ERR_OVERFLOW;
    }
    memcpy(spec->name, name, length + 1u);

    for (i = 0u; i < rank; ++i) {
        if (dims[i] <= 0) {
            return SNE_ERR_INVALID_FORMAT;
        }
        spec->dims[i] = dims[i];
    }

    status = onnx_fill_spec_dtype(onnx_type, elements, spec);
    if (status != SNE_OK) {
        return status;
    }

    spec->rank = (uint32_t)rank;
    spec->elem_count = elements;
    return SNE_OK;
}

static SneStatus onnx_ops_load(void *self, const char *path, SneModelInfo *out_info)
{
    size_t    in_count = 0u;
    size_t    out_count = 0u;
    size_t    i;
    SneStatus status;

    (void)self;

    if (path == NULL || out_info == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    memset(out_info, 0, sizeof(*out_info));
    if (path[0] == '\0') {
        return SNE_ERR_INVALID_ARG;
    }
    if (sne_backend_onnx_session_ready() != 0) {
        return SNE_ERR_INVALID_ARG;
    }

    status = sne_backend_onnx_create_env();
    if (status != SNE_OK) {
        return status;
    }
    status = sne_backend_onnx_create_session(path);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_backend_onnx_session_input_count(&in_count);
    if (status != SNE_OK) {
        goto fail;
    }
    status = sne_backend_onnx_session_output_count(&out_count);
    if (status != SNE_OK) {
        goto fail;
    }
    if (in_count == 0u || in_count > (size_t)SNE_ADAPTER_MAX_IO) {
        status = SNE_ERR_OVERFLOW;
        goto fail;
    }
    if (out_count == 0u || out_count > (size_t)SNE_ADAPTER_MAX_IO) {
        status = SNE_ERR_OVERFLOW;
        goto fail;
    }

    for (i = 0u; i < in_count; ++i) {
        status = onnx_fill_spec(1, i, &out_info->inputs[i]);
        if (status != SNE_OK) {
            goto fail;
        }
    }
    for (i = 0u; i < out_count; ++i) {
        status = onnx_fill_spec(0, i, &out_info->outputs[i]);
        if (status != SNE_OK) {
            goto fail;
        }
    }

    out_info->backend = SNE_BACKEND_ONNXRUNTIME;
    out_info->abi_version = SNE_ADAPTER_ABI_VERSION;
    out_info->input_count = (uint32_t)in_count;
    out_info->output_count = (uint32_t)out_count;
    out_info->parameter_count = 0u;
    return SNE_OK;

fail:
    memset(out_info, 0, sizeof(*out_info));
    sne_backend_onnx_release_session();
    return status;
}

/*
 * The adapter signature has no out length, so the capacity it passes is the
 * declared element count and the produced count is compared against it. A
 * graph that returns fewer elements than it declares is refused here rather
 * than reported as a short run.
 */
static SneStatus onnx_ops_run(void *self, const float *input, size_t input_len,
                              float *output, size_t output_len)
{
    size_t    written = 0u;
    SneStatus status;

    (void)self;

    if (input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (input_len == 0u || output_len == 0u) {
        return SNE_ERR_INVALID_ARG;
    }

    status = sne_backend_onnx_run(input, input_len, output, output_len, &written);
    if (status != SNE_OK) {
        return status;
    }
    if (written != output_len) {
        return SNE_ERR_INVALID_FORMAT;
    }
    return SNE_OK;
}

/*
 * Stage 6.15 - the declared type back to the runtime type.
 *
 * The reverse of onnx_element_width, and the same two types. A spec that
 * carries a type the engine cannot hand to the runtime is refused before
 * the core is reached.
 */
static SneStatus onnx_type_from_dtype(SneDataType dtype, ONNXTensorElementDataType *out_type)
{
    if (out_type == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;

    switch (dtype) {
    case SNE_DTYPE_F32:
        *out_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        return SNE_OK;
    case SNE_DTYPE_I64:
        *out_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        return SNE_OK;
    default:
        break;
    }

    return SNE_ERR_INVALID_FORMAT;
}

/*
 * Stage 6.15 - the typed run.
 *
 * The adapter has already checked both specs against the info it holds, so
 * the byte sizes here are the declared byte sizes and not a caller claim.
 * The core still compares them with the graph, because the graph is the
 * only authority on how many bytes an element takes.
 */
static SneStatus onnx_ops_run_spec(void *self, const SneTensorSpec *input_spec,
                                   const void *input, const SneTensorSpec *output_spec,
                                   void *output)
{
    ONNXTensorElementDataType input_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    ONNXTensorElementDataType output_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    size_t    produced = 0u;
    SneStatus status;

    (void)self;

    if (input_spec == NULL || output_spec == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (input_spec->byte_size == 0u || output_spec->byte_size == 0u) {
        return SNE_ERR_INVALID_ARG;
    }

    status = onnx_type_from_dtype(input_spec->dtype, &input_type);
    if (status != SNE_OK) {
        return status;
    }
    status = onnx_type_from_dtype(output_spec->dtype, &output_type);
    if (status != SNE_OK) {
        return status;
    }
    if (input_type != output_type) {
        return SNE_ERR_INVALID_FORMAT;
    }

    status = onnx_run_core(input, input_spec->byte_size, output, output_spec->byte_size,
                           input_type, &produced);
    if (status != SNE_OK) {
        return status;
    }
    if (produced != output_spec->elem_count) {
        return SNE_ERR_INVALID_FORMAT;
    }
    return SNE_OK;
}

static void onnx_ops_unload(void *self)
{
    (void)self;
    sne_backend_onnx_release_session();
}

static const char *onnx_ops_name(const void *self)
{
    (void)self;
    return "onnxruntime";
}
#endif
