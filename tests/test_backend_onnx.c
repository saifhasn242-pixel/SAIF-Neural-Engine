#include <stdio.h>
#include <string.h>

#include "ai/backend_native.h"
#include "ai/backend_onnx.h"
#include "ai/model_adapter.h"
#include "platform/sne_dynlib.h"

static int g_pass = 0;
static int g_fail = 0;

static void check(int condition, const char *label)
{
    if (condition) {
        g_pass += 1;
        printf("[PASS] %s\n", label);
    } else {
        g_fail += 1;
        printf("[FAIL] %s\n", label);
    }
}

static const void *fake_get_api(uint32_t version)
{
    (void)version;
    return NULL;
}

static const char *fake_version(void)
{
    return "1.2.3-fake";
}

static const char *null_version(void)
{
    return NULL;
}

static const char *long_version(void)
{
    return "0123456789abcdef";
}

static const SneOnnxApiBase g_no_get_api   = { NULL, fake_version };
static const SneOnnxApiBase g_no_version   = { fake_get_api, NULL };
static const SneOnnxApiBase g_complete     = { fake_get_api, fake_version };
static const SneOnnxApiBase g_null_version = { fake_get_api, null_version };
static const SneOnnxApiBase g_long_version = { fake_get_api, long_version };

/*
 * Stage 6.15 - a backend that carries int64.
 *
 * The engine has no int64 model file, so the byte path is driven through a
 * table the test registers itself. The graph is one axis of two elements on
 * both sides, and the typed run copies the input to the output, which is
 * enough to prove that the byte size and not the element count decides the
 * copy.
 */
#define FAKE_ELEMS 2u
#define FAKE_WIDTH 8u

static void fake_set_spec(SneTensorSpec *spec, const char *name)
{
    memset(spec, 0, sizeof(*spec));
    memcpy(spec->name, name, strlen(name) + 1u);
    spec->dtype = SNE_DTYPE_I64;
    spec->rank = 1u;
    spec->dims[0] = (int64_t)FAKE_ELEMS;
    spec->elem_count = FAKE_ELEMS;
    spec->byte_size = FAKE_ELEMS * FAKE_WIDTH;
}

static SneStatus fake_load(void *self, const char *path, SneModelInfo *out_info)
{
    (void)self;

    if (path == NULL || out_info == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->backend = SNE_BACKEND_LITERT;
    out_info->abi_version = SNE_ADAPTER_ABI_VERSION;
    out_info->input_count = 1u;
    out_info->output_count = 1u;
    out_info->parameter_count = 0u;
    fake_set_spec(&out_info->inputs[0], "X");
    fake_set_spec(&out_info->outputs[0], "Y");
    return SNE_OK;
}

static SneStatus fake_run(void *self, const float *input, size_t input_len,
                          float *output, size_t output_len)
{
    (void)self;
    (void)input;
    (void)input_len;
    (void)output;
    (void)output_len;
    return SNE_ERR_INVALID_ARG;
}

static SneStatus fake_run_spec(void *self, const SneTensorSpec *input_spec,
                               const void *input, const SneTensorSpec *output_spec,
                               void *output)
{
    (void)self;

    if (input_spec == NULL || output_spec == NULL || input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    memcpy(output, input, output_spec->byte_size);
    return SNE_OK;
}

static void fake_unload(void *self)
{
    (void)self;
}

static const char *fake_name(const void *self)
{
    (void)self;
    return "fake";
}

static const SneAdapterOps g_fake_ops = {
    0u,
    fake_load,
    fake_run,
    fake_unload,
    fake_name,
    fake_run_spec
};

static const SneAdapterOps g_fake_no_spec_ops = {
    0u,
    fake_load,
    fake_run,
    fake_unload,
    fake_name,
    NULL
};

int main(void)
{
    SneModelAdapter *adapter = NULL;
    const char *name;
    char buffer[64];
    char small[8];
    void *handle = NULL;
    void *symbol = NULL;
    SneStatus status;
    static int dummy = 0;

    printf("=== Running ONNX Seam Unit Tests ===\n");

    check(sne_backend_onnx_compiled() == 0, "onnx: the default build has no onnxruntime");
#if SNE_ONNX_HEADER_AVAILABLE
    check(sne_backend_onnx_ops() != NULL, "onnx: the header build exposes a table");
#else
    check(sne_backend_onnx_ops() == NULL, "onnx: the default build exposes no table");
#endif

    /*
     * Stage 6.12 - the table on the registry.
     *
     * The eleven checks below run in both builds and only their expectation
     * changes: the header build registers a real table, the default build
     * refuses and stores nothing. The count stays eleven either way, so the
     * total does not depend on which machine runs the suite.
     */
    sne_adapter_reset_registry();
#if SNE_ONNX_HEADER_AVAILABLE
    check(sne_backend_onnx_ops()->load != NULL && sne_backend_onnx_ops()->run != NULL &&
          sne_backend_onnx_ops()->unload != NULL,
          "onnx: the table has the three required calls");
    check(sne_backend_onnx_ops()->context_size == 0u, "onnx: the table asks for no context");
    check(sne_backend_onnx_ops()->backend_name != NULL &&
          strcmp(sne_backend_onnx_ops()->backend_name(NULL), "onnxruntime") == 0,
          "onnx: the table names the backend");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: the registry starts empty");
    check(sne_backend_onnx_register() == SNE_OK, "onnx: registering with the header succeeds");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) != NULL, "onnx: the registration is visible");
    check(sne_backend_onnx_register() == SNE_OK, "onnx: a second registration is accepted");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) != NULL, "onnx: the second registration keeps the table");
    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_OK, "create: builds the onnx adapter");
    check(adapter != NULL, "create: the onnx adapter is not NULL");
    sne_adapter_destroy(adapter);
    adapter = NULL;
    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, NULL) == SNE_ERR_NULL_PTR, "create: rejects a NULL out pointer");
#else
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: the registry starts empty");
    check(sne_backend_onnx_register() == SNE_ERR_INVALID_ARG, "onnx: registering without the library is refused");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: a refused registration stores nothing");
    check(sne_backend_onnx_register() == SNE_ERR_INVALID_ARG, "onnx: the refusal is stable");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: the second refusal stores nothing either");
    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_ERR_INVALID_ARG, "create: rejects the unregistered onnx backend");
    check(adapter == NULL, "create: leaves the out pointer NULL");
    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, NULL) == SNE_ERR_NULL_PTR, "create: rejects a NULL out pointer");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: the registry is still empty");
    check(sne_backend_onnx_register() == SNE_ERR_INVALID_ARG, "onnx: the refusal survives a second reset");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: nothing was stored by the second refusal");
#endif

    name = sne_adapter_backend_name(SNE_BACKEND_ONNXRUNTIME);
    check(name != NULL, "names: the onnx kind is named without a backend");
    check(name != NULL && strcmp(name, "unknown") != 0, "names: the onnx kind is not reported as unknown");

    check(sne_backend_native_register() == SNE_OK, "native: registers alongside");
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) != NULL, "native: is visible");
#if SNE_ONNX_HEADER_AVAILABLE
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) != NULL, "native: does not remove the onnx table");
#else
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "native: does not make onnx visible");
#endif
    check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_OK, "native: still builds an adapter");
    check(adapter != NULL, "native: the adapter is not NULL");
    sne_adapter_destroy(adapter);
    adapter = NULL;
#if SNE_ONNX_HEADER_AVAILABLE
    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_OK, "onnx: still builds while native is present");
    sne_adapter_destroy(adapter);
    adapter = NULL;
#else
    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_ERR_INVALID_ARG, "onnx: still refused while native is present");
#endif

    check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_OK, "native: rebuilds after destroy");
    sne_adapter_destroy(adapter);
    adapter = NULL;

    sne_adapter_reset_registry();
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) == NULL, "reset: clears the native backend too");
#if SNE_ONNX_HEADER_AVAILABLE
    check(sne_backend_onnx_register() == SNE_OK, "onnx: registers again on an empty registry");
#else
    check(sne_backend_onnx_register() == SNE_ERR_INVALID_ARG, "onnx: still refused on an empty registry");
#endif

    check(SNE_ADAPTER_ABI_VERSION == 1u, "abi: the adapter version is one");
    check(SNE_BACKEND_ONNXRUNTIME == 2, "kind: onnxruntime is two");

    check(sne_backend_onnx_bound() == 0, "bind: starts unbound");
    check(sne_backend_onnx_bind(NULL) == SNE_ERR_NULL_PTR, "bind: rejects a NULL table");
    check(sne_backend_onnx_bind(&g_no_get_api) == SNE_ERR_INVALID_ARG, "bind: rejects a table with no get_api");
    check(sne_backend_onnx_bind(&g_no_version) == SNE_ERR_INVALID_ARG, "bind: rejects a table with no get_version_string");
    check(sne_backend_onnx_bound() == 0, "bind: a rejected table leaves the seam unbound");
    check(sne_backend_onnx_bind(&g_complete) == SNE_OK, "bind: accepts a complete table");
    check(sne_backend_onnx_bound() == 1, "bind: reports bound after bind");

    check(sne_backend_onnx_version(NULL, sizeof buffer) == SNE_ERR_NULL_PTR, "version: rejects a NULL buffer");
    check(sne_backend_onnx_version(buffer, 0u) == SNE_ERR_INVALID_ARG, "version: rejects a zero size");
    check(sne_backend_onnx_version(buffer, sizeof buffer) == SNE_OK, "version: reads the version string");
    check(strcmp(buffer, "1.2.3-fake") == 0, "version: copies the version string");

    check(sne_backend_onnx_bind(&g_long_version) == SNE_OK, "bind: accepts the long version table");
    check(sne_backend_onnx_version(small, sizeof small) == SNE_ERR_OVERFLOW, "version: reports overflow on a short buffer");
    check(small[0] == '\0', "version: leaves the buffer empty on overflow");

    check(sne_backend_onnx_bind(&g_null_version) == SNE_OK, "bind: accepts the NULL version table");
    check(sne_backend_onnx_version(buffer, sizeof buffer) == SNE_ERR_INVALID_FORMAT, "version: reports a NULL version string");

    sne_backend_onnx_unbind();
    check(sne_backend_onnx_bound() == 0, "unbind: clears the binding");
    check(sne_backend_onnx_version(buffer, sizeof buffer) == SNE_ERR_INVALID_ARG, "version: refuses when unbound");

    check(sne_dynlib_open(NULL, &handle) == SNE_ERR_NULL_PTR, "dynlib: open rejects a NULL name");
    check(sne_dynlib_open("x.dll", NULL) == SNE_ERR_NULL_PTR, "dynlib: open rejects a NULL out handle");
    check(sne_dynlib_open("", &handle) == SNE_ERR_INVALID_ARG, "dynlib: open rejects an empty path");
    check(handle == NULL, "dynlib: a rejected open leaves the handle NULL");
    check(sne_dynlib_open("sne_no_such_library_9f3a.dll", &handle) != SNE_OK, "dynlib: open reports a missing library");
    check(handle == NULL, "dynlib: a missing library leaves the handle NULL");
    check(sne_dynlib_symbol(NULL, "x", &symbol) == SNE_ERR_NULL_PTR, "dynlib: symbol rejects a NULL handle");
    check(sne_dynlib_symbol((void *)&dummy, NULL, &symbol) == SNE_ERR_NULL_PTR, "dynlib: symbol rejects a NULL name");
    check(sne_dynlib_symbol((void *)&dummy, "x", NULL) == SNE_ERR_NULL_PTR, "dynlib: symbol rejects a NULL out pointer");
    sne_dynlib_close(NULL);
    check(1, "dynlib: close accepts a NULL handle without crashing");

    check(sne_backend_onnx_runtime_loaded() == 0, "runtime: nothing is loaded at start");

    status = sne_backend_onnx_load_runtime();
    check(status == SNE_OK || status == SNE_ERR_FILE_IO || status == SNE_ERR_INVALID_FORMAT || status == SNE_ERR_INVALID_ARG,
          "runtime: the load reports a defined status");
    check(sne_backend_onnx_runtime_loaded() == ((status == SNE_OK) ? 1 : 0),
          "runtime: the loaded flag matches the status");
    check((status == SNE_OK) == (sne_backend_onnx_last_step() == SNE_ONNX_STEP_NONE),
          "runtime: the step is none exactly when the load succeeded");
    printf("       onnxruntime load status: %d, step: %s\n",
           (int)status, sne_backend_onnx_step_name(sne_backend_onnx_last_step()));

    sne_backend_onnx_unload_runtime();
    check(sne_backend_onnx_runtime_loaded() == 0 && sne_backend_onnx_bound() == 0,
          "runtime: unload clears the binding and the handle");
    check(sne_backend_onnx_last_step() == SNE_ONNX_STEP_NONE, "runtime: unload clears the step");
    sne_backend_onnx_unload_runtime();
    check(sne_backend_onnx_runtime_loaded() == 0, "runtime: a second unload is safe");

    check(sne_backend_onnx_last_step() == SNE_ONNX_STEP_NONE, "step: starts at none");
    check(strcmp(sne_backend_onnx_step_name(SNE_ONNX_STEP_NONE), "none") == 0, "step: names none");
    check(strcmp(sne_backend_onnx_step_name(SNE_ONNX_STEP_OPEN), "open") == 0, "step: names open");
    check(strcmp(sne_backend_onnx_step_name(SNE_ONNX_STEP_SYMBOL), "symbol") == 0, "step: names symbol");
    check(strcmp(sne_backend_onnx_step_name(SNE_ONNX_STEP_ENTRY), "entry") == 0, "step: names entry");
    check(strcmp(sne_backend_onnx_step_name(SNE_ONNX_STEP_BIND), "bind") == 0, "step: names bind");
    check(strcmp(sne_backend_onnx_step_name((SneOnnxLoadStep)99), "unknown") == 0, "step: an out of range step is unknown");

    check(sne_backend_onnx_load_runtime_from(NULL) == SNE_ERR_NULL_PTR, "path: rejects a NULL path");
    check(sne_backend_onnx_last_step() == SNE_ONNX_STEP_NONE, "path: a NULL path records no step");
    check(sne_backend_onnx_load_runtime_from("") == SNE_ERR_INVALID_ARG, "path: rejects an empty path");
    check(sne_backend_onnx_last_step() == SNE_ONNX_STEP_OPEN, "path: an empty path fails at open");
    check(sne_backend_onnx_load_runtime_from("sne_no_such_library_9f3a.dll") == SNE_ERR_FILE_IO, "path: reports a missing library");
    check(sne_backend_onnx_last_step() == SNE_ONNX_STEP_OPEN, "path: a missing library fails at open");
    check(sne_backend_onnx_runtime_loaded() == 0, "path: a failed load leaves nothing loaded");

    if (sne_dynlib_supported()) {
        check(sne_backend_onnx_load_runtime_from("kernel32.dll") == SNE_ERR_INVALID_FORMAT,
              "path: a library without the entry point fails at symbol");
        check(sne_backend_onnx_last_step() == SNE_ONNX_STEP_SYMBOL,
              "path: the symbol failure is recorded");
        check(sne_backend_onnx_runtime_loaded() == 0,
              "path: a symbol failure leaves nothing loaded");
        check(sne_backend_onnx_bound() == 0,
              "path: a symbol failure leaves the seam unbound");
    }

#if SNE_ONNX_HEADER_AVAILABLE
    check(sne_backend_onnx_header_available() == 1, "header: the header build sees the header");
    check(SNE_ONNX_HEADER_AVAILABLE == sne_backend_onnx_header_available(),
          "header: the macro matches the function");
    check(sne_backend_onnx_api_version() != 0u, "header: the api version is non zero with the header");
    check(SNE_ONNX_API_VERSION == sne_backend_onnx_api_version(),
          "header: the macro version matches the function");
#else
    check(sne_backend_onnx_header_available() == 0, "header: the default build has no header");
    check(SNE_ONNX_HEADER_AVAILABLE == sne_backend_onnx_header_available(),
          "header: the macro matches the function");
    check(sne_backend_onnx_api_version() == 0u, "header: the api version is zero without the header");
    check(SNE_ONNX_API_VERSION == sne_backend_onnx_api_version(),
          "header: the macro version matches the function");
#endif

    check(sne_backend_onnx_bind(&g_complete) == SNE_OK, "api: the seam binds before resolve");
    check(sne_backend_onnx_api_table() == NULL, "api: no table before resolve");
#if SNE_ONNX_HEADER_AVAILABLE
    check(sne_backend_onnx_resolve_api() == SNE_ERR_INVALID_FORMAT,
          "api: resolve reports a NULL table from get_api");
    check(sne_backend_onnx_api_table() == NULL, "api: a NULL table leaves no table");
#else
    check(sne_backend_onnx_resolve_api() == SNE_ERR_INVALID_ARG, "api: resolve refuses without the header");
    check(sne_backend_onnx_api_table() == NULL, "api: a refused resolve leaves no table");
#endif
    check(sne_backend_onnx_bound() == 1, "api: a refused resolve leaves the seam bound");
    sne_backend_onnx_unbind();
    check(sne_backend_onnx_api_table() == NULL, "api: unbind leaves no table");

    check(strcmp(sne_backend_onnx_step_name(SNE_ONNX_STEP_API), "api") == 0, "step: names api");
    check((int)SNE_ONNX_STEP_API == 5, "step: the api step follows bind");
    check(sne_backend_onnx_resolve_api() == SNE_ERR_INVALID_ARG, "api: resolve refuses while unbound");
    check(sne_backend_onnx_api_table() == NULL, "api: an unbound resolve leaves no table");
    check(sne_backend_onnx_bound() == 0, "api: an unbound resolve leaves the seam unbound");

    status = sne_backend_onnx_load_runtime();
#if SNE_ONNX_HEADER_AVAILABLE
    check((status == SNE_OK) == (sne_backend_onnx_api_table() != NULL),
          "api: the table is present exactly when the load succeeded");
    check(status == SNE_OK || sne_backend_onnx_last_step() == SNE_ONNX_STEP_API ||
          sne_backend_onnx_last_step() == SNE_ONNX_STEP_OPEN ||
          sne_backend_onnx_last_step() == SNE_ONNX_STEP_SYMBOL,
          "api: a failed header load stops at or before the api step");
#else
    check(sne_backend_onnx_api_table() == NULL, "api: the load path leaves no table without the header");
    check(sne_backend_onnx_last_step() != SNE_ONNX_STEP_API,
          "api: the load path never records the api step without the header");
#endif
    sne_backend_onnx_unload_runtime();
    check(sne_backend_onnx_api_table() == NULL, "api: unload leaves no table");

    check(sne_backend_onnx_env_ready() == 0, "env: nothing is created at start");
    check(sne_backend_onnx_session_ready() == 0, "session: nothing is created at start");
    check(strcmp(sne_backend_onnx_step_name(SNE_ONNX_STEP_ENV), "env") == 0, "step: names env");
    check(strcmp(sne_backend_onnx_step_name(SNE_ONNX_STEP_SESSION), "session") == 0, "step: names session");
    check((int)SNE_ONNX_STEP_ENV == 6, "step: the env step follows api");
    check((int)SNE_ONNX_STEP_SESSION == 7, "step: the session step follows env");

    check(sne_backend_onnx_create_env() == SNE_ERR_INVALID_ARG, "env: create refuses without a table");
    check(sne_backend_onnx_env_ready() == 0, "env: a refused create leaves nothing");
    check(sne_backend_onnx_create_session(NULL) == SNE_ERR_NULL_PTR, "session: rejects a NULL path");
    check(sne_backend_onnx_create_session("") == SNE_ERR_INVALID_ARG, "session: rejects an empty path");
    check(sne_backend_onnx_create_session("sne_no_such_model_9f3a.onnx") == SNE_ERR_INVALID_ARG,
          "session: refuses without an env");
    check(sne_backend_onnx_session_ready() == 0, "session: a refused create leaves nothing");

    sne_backend_onnx_release_session();
    sne_backend_onnx_release_env();
    check(sne_backend_onnx_env_ready() == 0 && sne_backend_onnx_session_ready() == 0,
          "release: releasing nothing is safe");

    sne_backend_onnx_unload_runtime();
    check(sne_backend_onnx_env_ready() == 0 && sne_backend_onnx_session_ready() == 0,
          "unload: clears the env and the session");

#if SNE_ONNX_HEADER_AVAILABLE
    {
        SneStatus env_status;

        status = sne_backend_onnx_load_runtime();
        env_status = sne_backend_onnx_create_env();
        check((status == SNE_OK) == (env_status == SNE_OK),
              "env: the env exists exactly when the runtime loaded");
        check(sne_backend_onnx_env_ready() == ((env_status == SNE_OK) ? 1 : 0),
              "env: the ready flag matches the create status");
        if (env_status == SNE_OK) {
            check(sne_backend_onnx_create_session("sne_no_such_model_9f3a.onnx") == SNE_ERR_FILE_IO,
                  "session: reports a missing model file");
        } else {
            check(sne_backend_onnx_create_session("sne_no_such_model_9f3a.onnx") == SNE_ERR_INVALID_ARG,
                  "session: reports a missing model file");
        }
        check(sne_backend_onnx_session_ready() == 0, "session: a missing model leaves no session");
        sne_backend_onnx_unload_runtime();
        check(sne_backend_onnx_env_ready() == 0 && sne_backend_onnx_session_ready() == 0,
              "unload: releases the env and the session");
    }
#else
    check(sne_backend_onnx_create_env() == SNE_ERR_INVALID_ARG, "env: create refuses without the header");
    check(sne_backend_onnx_env_ready() == 0, "env: the ready flag stays clear without the header");
    check(sne_backend_onnx_create_session("sne_no_such_model_9f3a.onnx") == SNE_ERR_INVALID_ARG,
          "session: refuses without the header");
    check(sne_backend_onnx_session_ready() == 0, "session: the ready flag stays clear without the header");
    sne_backend_onnx_unload_runtime();
    check(sne_backend_onnx_env_ready() == 0 && sne_backend_onnx_session_ready() == 0,
          "unload: releases nothing without the header");
#endif

    /*
     * Stage 6.10 - the shape of the model.
     *
     * The refusals come first, so they are covered on every machine. The
     * model block after them is symmetric: every branch runs exactly nine
     * checks, so the total is the same whether the model file is present,
     * absent, or the runtime never loaded at all.
     *
     * Stage 6.11 adds the run to the same block. Six refusals run before any
     * session exists, and every branch below runs exactly six more, so the
     * total stays fixed at twelve whatever the machine has.
     */
    {
        size_t count = 123u;
        float  in_values[2];
        float  out_values[2];
        size_t written = 123u;

        in_values[0]  = 3.5f;
        in_values[1]  = -1.25f;
        out_values[0] = 0.0f;
        out_values[1] = 0.0f;

        check(sne_backend_onnx_session_input_count(NULL) == SNE_ERR_NULL_PTR,
              "count: rejects a NULL out pointer");
        check(sne_backend_onnx_session_output_count(NULL) == SNE_ERR_NULL_PTR,
              "count: the output count rejects a NULL out pointer");
        check(sne_backend_onnx_session_input_count(&count) == SNE_ERR_INVALID_ARG,
              "count: refuses without a session");
        check(count == 0u, "count: leaves the out zero on refusal");
        check(sne_backend_onnx_session_output_count(&count) == SNE_ERR_INVALID_ARG,
              "count: the output count refuses without a session");

        check(sne_backend_onnx_session_input_name(0u, NULL, sizeof buffer) == SNE_ERR_NULL_PTR,
              "names: rejects a NULL buffer");
        check(sne_backend_onnx_session_input_name(0u, buffer, 0u) == SNE_ERR_INVALID_ARG,
              "names: rejects a zero size");
        check(sne_backend_onnx_session_input_name(0u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
              "names: refuses without a session");
        check(buffer[0] == '\0', "names: leaves the buffer empty on refusal");
        check(sne_backend_onnx_session_output_name(0u, NULL, sizeof buffer) == SNE_ERR_NULL_PTR,
              "names: the output name rejects a NULL buffer");
        check(sne_backend_onnx_session_output_name(0u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
              "names: the output name refuses without a session");

        check(sne_backend_onnx_run(NULL, 2u, out_values, 2u, &written) == SNE_ERR_NULL_PTR,
              "run: rejects a NULL input");
        check(written == 0u, "run: leaves the out length zero on refusal");
        check(sne_backend_onnx_run(in_values, 2u, NULL, 2u, &written) == SNE_ERR_NULL_PTR,
              "run: rejects a NULL output");
        check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, NULL) == SNE_ERR_NULL_PTR,
              "run: rejects a NULL out length");
        check(sne_backend_onnx_run(in_values, 0u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
              "run: rejects a zero input length");
        check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
              "run: refuses without a session");

#if SNE_ONNX_HEADER_AVAILABLE
        {
            SneStatus env_status;
            SneStatus session_status;

            status = sne_backend_onnx_load_runtime();
            env_status = sne_backend_onnx_create_env();

            if (env_status == SNE_OK) {
                check(sne_backend_onnx_create_session("models/__absent__.onnx") == SNE_ERR_FILE_IO,
                      "session: a missing model reports file io only");
                session_status = sne_backend_onnx_create_session("models/tiny_identity.onnx");
                if (session_status == SNE_OK) {
                    size_t in_count = 0u;
                    size_t out_count = 0u;
                    char   tiny[1];

                    check(sne_backend_onnx_session_input_count(&in_count) == SNE_OK && in_count == 1u,
                          "count: the input count is one with the model");
                    check(sne_backend_onnx_session_output_count(&out_count) == SNE_OK && out_count == 1u,
                          "count: the output count is one with the model");
                    check(sne_backend_onnx_session_input_name(0u, buffer, sizeof buffer) == SNE_OK &&
                          strcmp(buffer, "X") == 0,
                          "names: the input name is X");
                    check(sne_backend_onnx_session_output_name(0u, buffer, sizeof buffer) == SNE_OK &&
                          strcmp(buffer, "Y") == 0,
                          "names: the output name is Y");
                    tiny[0] = 'x';
                    check(sne_backend_onnx_session_input_name(0u, tiny, sizeof tiny) == SNE_ERR_OVERFLOW,
                          "names: a short buffer reports overflow");
                    check(tiny[0] == '\0', "names: the buffer stays empty on overflow");
                    check(sne_backend_onnx_session_input_name(1u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
                          "names: an out of range index is refused");

                    check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_OK &&
                          out_values[0] == 3.5f && out_values[1] == -1.25f,
                          "run: the identity model copies the input");
                    check(written == 2u, "run: the identity model reports two elements");

                    out_values[0] = 0.0f;
                    out_values[1] = 0.0f;
                    check(sne_backend_onnx_run(in_values, 2u, out_values, 1u, &written) == SNE_ERR_OVERFLOW,
                          "run: a short output buffer is refused");
                    check(out_values[0] == 0.0f && out_values[1] == 0.0f,
                          "run: a refused run leaves the output untouched");
                    check(sne_backend_onnx_run(in_values, 1u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
                          "run: a wrong input length is refused");
                    check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_OK &&
                          out_values[0] == 3.5f && out_values[1] == -1.25f,
                          "run: a second run repeats the first");
                } else {
                    check(session_status == SNE_ERR_FILE_IO, "session: the model file is absent");
                    check(sne_backend_onnx_session_ready() == 0, "session: no session is left behind");
                    check(sne_backend_onnx_session_input_count(&count) == SNE_ERR_INVALID_ARG,
                          "count: the input count refuses without a session");
                    check(sne_backend_onnx_session_output_count(&count) == SNE_ERR_INVALID_ARG,
                          "count: the output count refuses without a session");
                    check(sne_backend_onnx_session_input_name(0u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
                          "names: the input name refuses without a session");
                    check(sne_backend_onnx_session_output_name(0u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
                          "names: the output name refuses without a session");
                    check(buffer[0] == '\0', "names: the buffer stays empty without a session");

                    check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
                          "run: refuses without a session");
                    check(written == 0u, "run: leaves the out length zero without a session");
                    check(out_values[0] == 0.0f && out_values[1] == 0.0f,
                          "run: the output stays untouched without a session");
                    check(sne_backend_onnx_run(in_values, 0u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
                          "run: a zero input length is refused without a session");
                    check(sne_backend_onnx_run(NULL, 2u, out_values, 2u, &written) == SNE_ERR_NULL_PTR,
                          "run: a NULL input is refused without a session");
                    check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, NULL) == SNE_ERR_NULL_PTR,
                          "run: a NULL out length is refused without a session");
                }
            } else {
                check(sne_backend_onnx_env_ready() == 0, "env: the runtime did not load so no env exists");
                check(sne_backend_onnx_create_session("models/__absent__.onnx") == SNE_ERR_INVALID_ARG,
                      "session: create refuses without an env");
                check(sne_backend_onnx_session_ready() == 0, "session: no session is left behind");
                check(sne_backend_onnx_session_input_count(&count) == SNE_ERR_INVALID_ARG,
                      "count: the input count refuses without a session");
                check(sne_backend_onnx_session_output_count(&count) == SNE_ERR_INVALID_ARG,
                      "count: the output count refuses without a session");
                check(sne_backend_onnx_session_input_name(0u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
                      "names: the input name refuses without a session");
                check(sne_backend_onnx_session_output_name(0u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
                      "names: the output name refuses without a session");
                check(buffer[0] == '\0', "names: the buffer stays empty without a session");

                check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
                      "run: refuses without an env");
                check(written == 0u, "run: leaves the out length zero without an env");
                check(out_values[0] == 0.0f && out_values[1] == 0.0f,
                      "run: the output stays untouched without an env");
                check(sne_backend_onnx_run(in_values, 0u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
                      "run: a zero input length is refused without an env");
                check(sne_backend_onnx_run(NULL, 2u, out_values, 2u, &written) == SNE_ERR_NULL_PTR,
                      "run: a NULL input is refused without an env");
                check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, NULL) == SNE_ERR_NULL_PTR,
                      "run: a NULL out length is refused without an env");
            }

            sne_backend_onnx_unload_runtime();
            check(sne_backend_onnx_env_ready() == 0 && sne_backend_onnx_session_ready() == 0,
                  "unload: releases the env and the session");
        }
#else
        check(sne_backend_onnx_env_ready() == 0, "env: the runtime did not load so no env exists");
        check(sne_backend_onnx_create_session("models/__absent__.onnx") == SNE_ERR_INVALID_ARG,
              "session: create refuses without an env");
        check(sne_backend_onnx_session_ready() == 0, "session: no session is left behind");
        check(sne_backend_onnx_session_input_count(&count) == SNE_ERR_INVALID_ARG,
              "count: the input count refuses without a session");
        check(sne_backend_onnx_session_output_count(&count) == SNE_ERR_INVALID_ARG,
              "count: the output count refuses without a session");
        check(sne_backend_onnx_session_input_name(0u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
              "names: the input name refuses without a session");
        check(sne_backend_onnx_session_output_name(0u, buffer, sizeof buffer) == SNE_ERR_INVALID_ARG,
              "names: the output name refuses without a session");
        check(buffer[0] == '\0', "names: the buffer stays empty without a session");

        check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
              "run: refuses without the header");
        check(written == 0u, "run: leaves the out length zero without the header");
        check(out_values[0] == 0.0f && out_values[1] == 0.0f,
              "run: the output stays untouched without the header");
        check(sne_backend_onnx_run(in_values, 0u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
              "run: a zero input length is refused without the header");
        check(sne_backend_onnx_run(NULL, 2u, out_values, 2u, &written) == SNE_ERR_NULL_PTR,
              "run: a NULL input is refused without the header");
        check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, NULL) == SNE_ERR_NULL_PTR,
              "run: a NULL out length is refused without the header");

        sne_backend_onnx_unload_runtime();
        check(sne_backend_onnx_env_ready() == 0 && sne_backend_onnx_session_ready() == 0,
              "unload: releases the env and the session");
#endif
    }

    /*
     * Stage 6.12 - the table end to end.
     *
     * Six refusals run in both builds and every branch below runs exactly
     * seven more, so this block adds thirteen checks whatever the machine
     * has. The header branch splits on the load status instead of assuming
     * the model file is there, because the runtime may be missing even when
     * the header was visible at build time.
     */
    {
        SneModelInfo info;
        SneStatus    load_status;
        float        in_values[2];
        float        out_values[2];

        in_values[0]  = 3.5f;
        in_values[1]  = -1.25f;
        out_values[0] = 0.0f;
        out_values[1] = 0.0f;

        check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, NULL) == SNE_ERR_NULL_PTR,
              "adapter: create rejects a NULL out pointer");
        check(sne_adapter_load(NULL, "models/tiny_identity.onnx") == SNE_ERR_NULL_PTR,
              "adapter: load rejects a NULL adapter");
        check(sne_adapter_run(NULL, in_values, 2u, out_values, 2u) == SNE_ERR_NULL_PTR,
              "adapter: run rejects a NULL adapter");
        check(sne_adapter_info(NULL, &info) == SNE_ERR_NULL_PTR,
              "adapter: info rejects a NULL adapter");
        check(sne_adapter_validate_input(NULL, 2u) == SNE_ERR_NULL_PTR,
              "adapter: validate rejects a NULL adapter");
        sne_adapter_destroy(NULL);
        check(1, "adapter: destroy accepts a NULL adapter");

#if SNE_ONNX_HEADER_AVAILABLE
        check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_OK && adapter != NULL,
              "adapter: builds from the registered table");
        check(sne_adapter_info(adapter, &info) == SNE_ERR_INVALID_ARG,
              "adapter: info refuses before load");

        load_status = sne_adapter_load(adapter, "models/tiny_identity.onnx");
        if (load_status == SNE_OK) {
            check(sne_adapter_info(adapter, &info) == SNE_OK && info.input_count == 1u &&
                  info.output_count == 1u && info.outputs[0].elem_count == 2u &&
                  strcmp(info.inputs[0].name, "X") == 0 && strcmp(info.outputs[0].name, "Y") == 0,
                  "adapter: the info matches the graph");
            check(sne_adapter_run(adapter, in_values, 2u, out_values, 2u) == SNE_OK &&
                  out_values[0] == 3.5f && out_values[1] == -1.25f,
                  "adapter: run reaches the graph");
            check(sne_adapter_run(adapter, in_values, 1u, out_values, 2u) == SNE_ERR_OUT_OF_RANGE,
                  "adapter: a wrong input length is refused before the table");
            check(sne_adapter_load(adapter, "models/__absent__.onnx") == SNE_ERR_FILE_IO,
                  "adapter: a second load reports a missing model");
        } else {
            check(load_status == SNE_ERR_INVALID_ARG || load_status == SNE_ERR_FILE_IO,
                  "adapter: the load reports a defined status");
            check(sne_adapter_run(adapter, in_values, 2u, out_values, 2u) == SNE_ERR_INVALID_ARG,
                  "adapter: run refuses before load");
            check(sne_adapter_run(adapter, in_values, 1u, out_values, 2u) == SNE_ERR_INVALID_ARG,
                  "adapter: a wrong input length is refused before load");
            check(sne_backend_onnx_session_ready() == 0, "adapter: no session is left behind");
        }

        sne_adapter_destroy(adapter);
        adapter = NULL;
        check(sne_backend_onnx_session_ready() == 0, "adapter: destroy releases the session");
        sne_backend_onnx_unload_runtime();
#else
        (void)load_status;
        check(sne_backend_onnx_ops() == NULL, "adapter: there is no table without the header");
        check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL,
              "adapter: the registry stays empty without the header");
        check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_ERR_INVALID_ARG,
              "adapter: create refuses without the header");
        check(adapter == NULL, "adapter: create leaves the out pointer NULL");
        check(sne_backend_onnx_session_ready() == 0, "adapter: no session exists without the header");
        check(sne_backend_onnx_env_ready() == 0, "adapter: no env exists without the header");
        check(sne_adapter_dtype_size(SNE_DTYPE_F32) == 4u, "adapter: the float width is four");
#endif
    }

    /*
     * Stage 6.13 - the element type of a tensor.
     *
     * The width table is public, so the four width checks run in both
     * builds. The graph checks after them split on the header, and every
     * branch runs exactly five more, so this block adds nine checks
     * whatever the machine has.
     */
    {
        check(sne_adapter_dtype_size(SNE_DTYPE_F32) == 4u, "dtype: the float width is four");
        check(sne_adapter_dtype_size(SNE_DTYPE_I64) == 8u, "dtype: the int64 width is eight");
        check(sne_adapter_dtype_size(SNE_DTYPE_UNKNOWN) == 0u, "dtype: the unknown width is zero");
        check(sne_adapter_dtype_size(SNE_DTYPE_F32) == sizeof(float),
              "dtype: the float width matches sizeof float");

#if SNE_ONNX_HEADER_AVAILABLE
        {
            SneModelInfo info;
            SneStatus    load_status;

            check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_OK && adapter != NULL,
                  "dtype: the adapter is built for the probe");

            load_status = sne_adapter_load(adapter, "models/tiny_identity.onnx");
            if (load_status == SNE_OK) {
                check(sne_adapter_info(adapter, &info) == SNE_OK,
                      "dtype: the probe info is available");
                check(info.inputs[0].dtype == SNE_DTYPE_F32 &&
                      info.outputs[0].dtype == SNE_DTYPE_F32,
                      "dtype: the identity graph is float on both sides");
                check(info.inputs[0].byte_size == info.inputs[0].elem_count * sizeof(float) &&
                      info.outputs[0].byte_size == info.outputs[0].elem_count * sizeof(float),
                      "dtype: the byte size follows the width on both sides");
                check(sne_adapter_validate_input(adapter, 2u) == SNE_OK,
                      "dtype: the loaded graph accepts its own length");
            } else {
                check(load_status == SNE_ERR_INVALID_ARG || load_status == SNE_ERR_FILE_IO,
                      "dtype: the probe load reports a defined status");
                check(sne_adapter_info(adapter, &info) == SNE_ERR_INVALID_ARG,
                      "dtype: a refused load leaves no info");
                check(sne_adapter_validate_input(adapter, 2u) != SNE_OK,
                      "dtype: a refused load leaves no valid graph");
                check(sne_backend_onnx_session_ready() == 0,
                      "dtype: a refused load leaves no session");
            }

            sne_adapter_destroy(adapter);
            adapter = NULL;
            sne_backend_onnx_unload_runtime();
        }
#else
        check(sne_adapter_dtype_size(SNE_DTYPE_F64) == 8u, "dtype: the double width is eight");
        check(sne_adapter_dtype_size(SNE_DTYPE_I32) == 4u, "dtype: the int32 width is four");
        check(sne_adapter_dtype_size(SNE_DTYPE_I8) == 1u, "dtype: the int8 width is one");
        check(sne_adapter_dtype_size(SNE_DTYPE_U8) == 1u, "dtype: the uint8 width is one");
        check(sne_adapter_dtype_size(SNE_DTYPE_F32) * 2u == 8u,
              "dtype: the float width doubles to eight");
#endif
    }

    /*
     * Stage 6.14 - the element type on the run path.
     *
     * The four refusals run in both builds. Every branch after them runs
     * exactly four more, so this block adds eight checks whatever the
     * machine has.
     */
    {
        float  in_values[2];
        float  out_values[2];
        size_t written = 123u;

        in_values[0]  = 3.5f;
        in_values[1]  = -1.25f;
        out_values[0] = 0.0f;
        out_values[1] = 0.0f;

        check(sne_backend_onnx_run(in_values, 2u, out_values, 0u, &written) == SNE_ERR_INVALID_ARG,
              "run: a zero output capacity is refused");
        check(written == 0u, "run: the out length stays zero on a zero capacity");
        check(sne_backend_onnx_run(in_values, 0u, out_values, 0u, &written) == SNE_ERR_INVALID_ARG,
              "run: a zero input length with a zero capacity is refused");
        check(sne_backend_onnx_run(in_values, 2u, NULL, 0u, &written) == SNE_ERR_NULL_PTR,
              "run: a NULL output with a zero capacity is refused");

#if SNE_ONNX_HEADER_AVAILABLE
        {
            SneStatus load_status;

            check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_OK && adapter != NULL,
                  "dtype: the adapter is built for the typed run");
            load_status = sne_adapter_load(adapter, "models/tiny_identity.onnx");
            if (load_status == SNE_OK) {
                check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_OK &&
                      out_values[0] == 3.5f && out_values[1] == -1.25f,
                      "run: the typed path copies the input");
                check(written == 2u, "run: the typed path reports two elements");
                out_values[0] = 0.0f;
                out_values[1] = 0.0f;
                check(sne_backend_onnx_run(in_values, 2u, out_values, 1u, &written) == SNE_ERR_OVERFLOW &&
                      out_values[0] == 0.0f && out_values[1] == 0.0f,
                      "run: a short capacity is refused on the typed path");
            } else {
                check(load_status == SNE_ERR_INVALID_ARG || load_status == SNE_ERR_FILE_IO,
                      "dtype: the typed load reports a defined status");
                check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG &&
                      written == 0u,
                      "run: the typed path refuses without a session");
                check(out_values[0] == 0.0f && out_values[1] == 0.0f,
                      "run: the typed path leaves the output untouched");
            }

            sne_adapter_destroy(adapter);
            adapter = NULL;
            sne_backend_onnx_unload_runtime();
        }
#else
        check(sne_backend_onnx_run(in_values, 2u, out_values, 2u, &written) == SNE_ERR_INVALID_ARG,
              "run: the typed path refuses without the header");
        check(written == 0u, "run: the typed path leaves the out length zero without the header");
        check(out_values[0] == 0.0f && out_values[1] == 0.0f,
              "run: the typed path leaves the output untouched without the header");
        check(sne_adapter_dtype_size(SNE_DTYPE_I64) == 8u,
              "dtype: the int64 width stays eight on the typed path");
#endif
    }

    /*
     * Stage 6.15 - the typed run through the adapter.
     *
     * The fake table is registered by the test, so every check below runs
     * in both builds and the total does not depend on the machine. The
     * refusals come first, then the int64 copy, then the same table without
     * a typed run.
     */
    {
        SneModelInfo  info;
        SneTensorSpec in_spec;
        SneTensorSpec out_spec;
        int64_t       in_values[2];
        int64_t       out_values[2];

        in_values[0]  = 7;
        in_values[1]  = -9;
        out_values[0] = 0;
        out_values[1] = 0;

        check(sne_adapter_run_spec(NULL, NULL, NULL, NULL, NULL) == SNE_ERR_NULL_PTR,
              "spec: run rejects a NULL adapter");

        sne_adapter_reset_registry();
        check(sne_adapter_register(SNE_BACKEND_LITERT, &g_fake_ops) == SNE_OK,
              "spec: the fake table registers");
        check(sne_adapter_create(SNE_BACKEND_LITERT, &adapter) == SNE_OK && adapter != NULL,
              "spec: the fake adapter is built");

        memset(&in_spec, 0, sizeof in_spec);
        in_spec.dtype = SNE_DTYPE_I64;
        in_spec.rank = 1u;
        in_spec.dims[0] = (int64_t)FAKE_ELEMS;
        in_spec.elem_count = FAKE_ELEMS;
        in_spec.byte_size = FAKE_ELEMS * FAKE_WIDTH;
        out_spec = in_spec;

        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_ERR_INVALID_ARG,
              "spec: run refuses before load");
        check(sne_adapter_load(adapter, "fake") == SNE_OK, "spec: the fake graph loads");
        check(sne_adapter_info(adapter, &info) == SNE_OK &&
              info.inputs[0].dtype == SNE_DTYPE_I64 &&
              info.inputs[0].byte_size == FAKE_ELEMS * FAKE_WIDTH,
              "spec: the fake graph declares int64");

        in_spec  = info.inputs[0];
        out_spec = info.outputs[0];

        check(sne_adapter_run_spec(adapter, NULL, in_values, &out_spec, out_values) == SNE_ERR_NULL_PTR,
              "spec: run rejects a NULL input spec");
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, NULL, out_values) == SNE_ERR_NULL_PTR,
              "spec: run rejects a NULL output spec");
        check(sne_adapter_run_spec(adapter, &in_spec, NULL, &out_spec, out_values) == SNE_ERR_NULL_PTR,
              "spec: run rejects a NULL input buffer");
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, NULL) == SNE_ERR_NULL_PTR,
              "spec: run rejects a NULL output buffer");

        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_OK &&
              out_values[0] == 7 && out_values[1] == -9,
              "spec: the int64 path copies the input");

        out_values[0] = 0;
        out_values[1] = 0;
        in_spec.dtype = SNE_DTYPE_F32;
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_ERR_INVALID_FORMAT &&
              out_values[0] == 0 && out_values[1] == 0,
              "spec: a float spec is refused on an int64 graph");

        in_spec = info.inputs[0];
        in_spec.elem_count = 1u;
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_ERR_OUT_OF_RANGE,
              "spec: a short element count is refused");

        in_spec = info.inputs[0];
        in_spec.byte_size = 4u;
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_ERR_INVALID_FORMAT,
              "spec: a wrong byte size is refused");

        in_spec = info.inputs[0];
        in_spec.rank = 0u;
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_ERR_INVALID_FORMAT,
              "spec: a zero rank is refused");

        in_spec = info.inputs[0];
        out_spec.dtype = SNE_DTYPE_I32;
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_ERR_INVALID_FORMAT,
              "spec: a wrong output dtype is refused");

        out_spec = info.outputs[0];
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_OK &&
              out_values[0] == 7 && out_values[1] == -9,
              "spec: the refused runs left the graph usable");

        sne_adapter_destroy(adapter);
        adapter = NULL;

        check(sne_adapter_register(SNE_BACKEND_LITERT, &g_fake_no_spec_ops) == SNE_OK,
              "spec: the table without a typed run registers");
        check(sne_adapter_create(SNE_BACKEND_LITERT, &adapter) == SNE_OK && adapter != NULL,
              "spec: the adapter without a typed run is built");
        check(sne_adapter_load(adapter, "fake") == SNE_OK,
              "spec: the graph loads without a typed run");
        check(sne_adapter_run_spec(adapter, &in_spec, in_values, &out_spec, out_values) == SNE_ERR_INVALID_ARG,
              "spec: a missing typed run is refused");

        sne_adapter_destroy(adapter);
        adapter = NULL;
        sne_adapter_reset_registry();
        check(sne_adapter_lookup(SNE_BACKEND_LITERT) == NULL,
              "spec: the fake table is gone after the reset");
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
