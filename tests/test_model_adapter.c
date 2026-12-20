#include <math.h>
#include <stdio.h>
#include <string.h>

#include "ai/model_adapter.h"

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

typedef struct FakeCtx {
    int loads;
    int runs;
} FakeCtx;

enum {
    FAKE_MODE_OK = 0,
    FAKE_MODE_BAD_ABI = 1,
    FAKE_MODE_NO_INPUTS = 2,
    FAKE_MODE_BAD_BYTES = 3,
    FAKE_MODE_BAD_RANK = 4,
    FAKE_MODE_ZERO_ELEMS = 5,
    FAKE_MODE_DIMS_MISMATCH = 6
};

static int g_fake_unloads = 0;
static int g_fake_mode = FAKE_MODE_OK;

static SneStatus fake_load(void *self, const char *path, SneModelInfo *out_info)
{
    FakeCtx *ctx = (FakeCtx *)self;

    if (ctx == NULL || path == NULL || out_info == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    ctx->loads += 1;
    if (strcmp(path, "fail") == 0) {
        return SNE_ERR_FILE_IO;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->backend = SNE_BACKEND_NATIVE;
    out_info->abi_version = SNE_ADAPTER_ABI_VERSION;
    out_info->input_count = 2u;
    out_info->output_count = 1u;
    out_info->parameter_count = 17u;

    out_info->inputs[0].name[0] = 'x';
    out_info->inputs[0].dtype = SNE_DTYPE_F32;
    out_info->inputs[0].rank = 2u;
    out_info->inputs[0].dims[0] = 1;
    out_info->inputs[0].dims[1] = 2;
    out_info->inputs[0].elem_count = 2u;
    out_info->inputs[0].byte_size = 8u;

    out_info->inputs[1].name[0] = 'y';
    out_info->inputs[1].dtype = SNE_DTYPE_F32;
    out_info->inputs[1].rank = 1u;
    out_info->inputs[1].dims[0] = 2;
    out_info->inputs[1].elem_count = 2u;
    out_info->inputs[1].byte_size = 8u;

    out_info->outputs[0].name[0] = 'z';
    out_info->outputs[0].dtype = SNE_DTYPE_F32;
    out_info->outputs[0].rank = 1u;
    out_info->outputs[0].dims[0] = 1;
    out_info->outputs[0].elem_count = 1u;
    out_info->outputs[0].byte_size = 4u;

    switch (g_fake_mode) {
    case FAKE_MODE_BAD_ABI:
        out_info->abi_version = SNE_ADAPTER_ABI_VERSION + 1u;
        break;
    case FAKE_MODE_NO_INPUTS:
        out_info->input_count = 0u;
        break;
    case FAKE_MODE_BAD_BYTES:
        out_info->inputs[0].byte_size = 7u;
        break;
    case FAKE_MODE_BAD_RANK:
        out_info->inputs[0].rank = SNE_ADAPTER_MAX_DIMS + 1u;
        break;
    case FAKE_MODE_ZERO_ELEMS:
        out_info->outputs[0].elem_count = 0u;
        break;
    case FAKE_MODE_DIMS_MISMATCH:
        out_info->inputs[1].dims[0] = 3;
        break;
    default:
        break;
    }
    return SNE_OK;
}

static SneStatus fake_run(void *self, const float *input, size_t input_len,
                          float *output, size_t output_len)
{
    FakeCtx *ctx = (FakeCtx *)self;

    if (ctx == NULL || input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (input_len != 2u) {
        return SNE_ERR_OUT_OF_RANGE;
    }
    if (output_len != 1u) {
        return SNE_ERR_OUT_OF_RANGE;
    }
    ctx->runs += 1;
    output[0] = input[0] + 2.0f * input[1];
    return SNE_OK;
}

/*
 * Stage 6.16 - the typed run of the fake backend.
 *
 * The adapter checks the specs before this call, so the body only has to
 * prove that the bytes reached the backend and that the result came back.
 */
static SneStatus fake_run_spec(void *self, const SneTensorSpec *input_spec,
                               const void *input, const SneTensorSpec *output_spec,
                               void *output)
{
    FakeCtx     *ctx = (FakeCtx *)self;
    const float *in_values = (const float *)input;
    float       *out_values = (float *)output;

    if (ctx == NULL || input_spec == NULL || output_spec == NULL ||
        input == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    ctx->runs += 1;
    out_values[0] = in_values[0] + 2.0f * in_values[1];
    return SNE_OK;
}

static void fake_unload(void *self)
{
    (void)self;
    g_fake_unloads += 1;
}

static const char *fake_backend_name(const void *self)
{
    (void)self;
    return "fake";
}

static const SneAdapterOps g_fake_ops = {
    .context_size = sizeof(FakeCtx),
    .load = fake_load,
    .run = fake_run,
    .unload = fake_unload,
    .backend_name = fake_backend_name,
    .run_spec = fake_run_spec
};

int main(void)
{
    SneModelAdapter *adapter = NULL;
    SneAdapterOps bad_ops;
    SneModelInfo info;
    SneStatus status;
    float in2[2];
    float out1[1];
    int unloads_before;
    size_t i;

    printf("=== Running Model Adapter Unit Tests ===\n");

    check(sne_adapter_dtype_size(SNE_DTYPE_F32) == 4u, "dtype: f32 is four bytes");
    check(sne_adapter_dtype_size(SNE_DTYPE_F64) == 8u, "dtype: f64 is eight bytes");
    check(sne_adapter_dtype_size(SNE_DTYPE_I8) == 1u, "dtype: i8 is one byte");
    check(sne_adapter_dtype_size(SNE_DTYPE_U8) == 1u, "dtype: u8 is one byte");
    check(sne_adapter_dtype_size(SNE_DTYPE_I32) == 4u, "dtype: i32 is four bytes");
    check(sne_adapter_dtype_size(SNE_DTYPE_I64) == 8u, "dtype: i64 is eight bytes");
    check(sne_adapter_dtype_size(SNE_DTYPE_UNKNOWN) == 0u, "dtype: unknown has no width");
    check(sne_adapter_dtype_size((SneDataType)99) == 0u, "dtype: an out of range value has no width");

    check(strcmp(sne_adapter_backend_name(SNE_BACKEND_NONE), "none") == 0, "names: none is named");
    check(strcmp(sne_adapter_backend_name(SNE_BACKEND_NATIVE), "native") == 0, "names: native is named");
    check(strcmp(sne_adapter_backend_name(SNE_BACKEND_ONNXRUNTIME), "onnxruntime") == 0, "names: onnxruntime is named");
    check(strcmp(sne_adapter_backend_name(SNE_BACKEND_LITERT), "litert") == 0, "names: litert is named");
    check(strcmp(sne_adapter_backend_name(SNE_BACKEND_GGML), "ggml") == 0, "names: ggml is named");
    check(strcmp(sne_adapter_backend_name((SneBackendKind)99), "unknown") == 0, "names: an out of range kind is unknown");

    sne_adapter_reset_registry();
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) == NULL, "registry: starts empty");
    check(sne_adapter_lookup(SNE_BACKEND_NONE) == NULL, "registry: none is never registered");
    check(sne_adapter_register(SNE_BACKEND_NATIVE, NULL) == SNE_ERR_NULL_PTR, "registry: rejects a NULL table");
    check(sne_adapter_register(SNE_BACKEND_NONE, &g_fake_ops) == SNE_ERR_INVALID_ARG, "registry: rejects the none kind");

    bad_ops = g_fake_ops;
    bad_ops.load = NULL;
    check(sne_adapter_register(SNE_BACKEND_NATIVE, &bad_ops) == SNE_ERR_INVALID_ARG, "registry: rejects a missing load");
    bad_ops = g_fake_ops;
    bad_ops.run = NULL;
    check(sne_adapter_register(SNE_BACKEND_NATIVE, &bad_ops) == SNE_ERR_INVALID_ARG, "registry: rejects a missing run");
    bad_ops = g_fake_ops;
    bad_ops.unload = NULL;
    check(sne_adapter_register(SNE_BACKEND_NATIVE, &bad_ops) == SNE_ERR_INVALID_ARG, "registry: rejects a missing unload");
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) == NULL, "registry: a rejected table is not stored");

    check(sne_adapter_register(SNE_BACKEND_NATIVE, &g_fake_ops) == SNE_OK, "registry: accepts a complete table");
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) != NULL, "registry: the backend becomes visible");
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE)->context_size == sizeof(FakeCtx), "registry: the stored table is the one registered");

    bad_ops = g_fake_ops;
    bad_ops.context_size = 0u;
    check(sne_adapter_register(SNE_BACKEND_NATIVE, &bad_ops) == SNE_OK, "registry: re-registering a kind succeeds");
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE)->context_size == 0u, "registry: re-registering replaces the table");
    check(sne_adapter_register(SNE_BACKEND_NATIVE, &g_fake_ops) == SNE_OK, "registry: the original table is restored");

    sne_adapter_reset_registry();
    status = SNE_OK;
    for (i = 0u; i < SNE_ADAPTER_MAX_BACKENDS; ++i) {
        if (sne_adapter_register((SneBackendKind)(90 + (int)i), &g_fake_ops) != SNE_OK) {
            status = SNE_ERR_LOGIC_CYCLE;
        }
    }
    check(status == SNE_OK, "registry: fills the table up to the maximum");
    check(sne_adapter_register((SneBackendKind)120, &g_fake_ops) == SNE_ERR_OUT_OF_RANGE, "registry: rejects an overflow of the table");
    sne_adapter_reset_registry();
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) == NULL, "registry: reset clears the table");

    check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_ERR_INVALID_ARG, "create: rejects an unregistered backend");
    check(adapter == NULL, "create: leaves the out pointer NULL on failure");
    check(sne_adapter_create(SNE_BACKEND_NATIVE, NULL) == SNE_ERR_NULL_PTR, "create: rejects a NULL out pointer");
    check(sne_adapter_create(SNE_BACKEND_NONE, &adapter) == SNE_ERR_INVALID_ARG, "create: rejects the none kind");
    check(sne_adapter_register(SNE_BACKEND_NATIVE, &g_fake_ops) == SNE_OK, "create: the fake backend registers");
    check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_OK, "create: builds an adapter");
    check(adapter != NULL, "create: returns a non NULL adapter");

    check(sne_adapter_load(NULL, "models/fake.sne") == SNE_ERR_NULL_PTR, "load: rejects a NULL adapter");
    check(sne_adapter_load(adapter, NULL) == SNE_ERR_NULL_PTR, "load: rejects a NULL path");
    check(sne_adapter_load(adapter, "") == SNE_ERR_INVALID_ARG, "load: rejects an empty path");
    check(sne_adapter_info(adapter, &info) == SNE_ERR_INVALID_ARG, "info: is unavailable before load");
    check(sne_adapter_validate_input(adapter, 2u) == SNE_ERR_INVALID_ARG, "validate: is unavailable before load");
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_ERR_INVALID_ARG, "run: is unavailable before load");
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_OK, "load: accepts a valid path");

    check(sne_adapter_info(NULL, &info) == SNE_ERR_NULL_PTR, "info: rejects a NULL adapter");
    check(sne_adapter_info(adapter, NULL) == SNE_ERR_NULL_PTR, "info: rejects a NULL out pointer");
    check(sne_adapter_info(adapter, &info) == SNE_OK, "info: is available after load");
    check(info.abi_version == SNE_ADAPTER_ABI_VERSION, "info: the abi version matches");
    check(info.input_count == 2u, "info: two inputs are reported");
    check(info.output_count == 1u, "info: one output is reported");
    check(info.inputs[0].elem_count == 2u, "info: the first input holds two elements");
    check(info.inputs[0].byte_size == 8u, "info: the first input holds eight bytes");
    check(info.outputs[0].elem_count == 1u, "info: the output holds one element");
    check(info.parameter_count == 17u, "info: the parameter count is forwarded");
    check(strcmp(info.inputs[0].name, "x") == 0, "info: the tensor names are forwarded");

    check(sne_adapter_validate_input(NULL, 2u) == SNE_ERR_NULL_PTR, "validate: rejects a NULL adapter");
    check(sne_adapter_validate_input(adapter, 3u) == SNE_ERR_OUT_OF_RANGE, "validate: rejects a longer input");
    check(sne_adapter_validate_input(adapter, 1u) == SNE_ERR_OUT_OF_RANGE, "validate: rejects a shorter input");
    check(sne_adapter_validate_input(adapter, 0u) == SNE_ERR_OUT_OF_RANGE, "validate: rejects an empty input");
    check(sne_adapter_validate_input(adapter, 2u) == SNE_OK, "validate: accepts the declared width");

    in2[0] = 1.0f;
    in2[1] = 0.0f;
    out1[0] = -1.0f;
    check(sne_adapter_run(NULL, in2, 2u, out1, 1u) == SNE_ERR_NULL_PTR, "run: rejects a NULL adapter");
    check(sne_adapter_run(adapter, NULL, 2u, out1, 1u) == SNE_ERR_NULL_PTR, "run: rejects a NULL input");
    check(sne_adapter_run(adapter, in2, 2u, NULL, 1u) == SNE_ERR_NULL_PTR, "run: rejects a NULL output");
    check(sne_adapter_run(adapter, in2, 3u, out1, 1u) == SNE_ERR_OUT_OF_RANGE, "run: rejects a wrong input length");
    check(sne_adapter_run(adapter, in2, 2u, out1, 2u) == SNE_ERR_OUT_OF_RANGE, "run: rejects a wrong output length");
    check(out1[0] == -1.0f, "run: leaves the output untouched on rejection");
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_OK, "run: executes a valid call");
    check(fabs((double)out1[0] - 1.0) < 1e-6, "run: the fake backend returns the expected value");
    in2[0] = 0.0f;
    in2[1] = 1.0f;
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_OK, "run: executes a second valid call");
    check(fabs((double)out1[0] - 2.0) < 1e-6, "run: the second value is the expected one");

    check(sne_adapter_load(adapter, "fail") == SNE_ERR_FILE_IO, "load: forwards a backend failure");
    check(sne_adapter_info(adapter, &info) == SNE_ERR_INVALID_ARG, "load: a failed reload leaves the adapter unloaded");
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_ERR_INVALID_ARG, "load: a failed reload blocks execution");
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_OK, "load: recovers after a failure");

    g_fake_mode = FAKE_MODE_BAD_ABI;
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_ERR_INVALID_FORMAT, "info: rejects a foreign abi version");
    g_fake_mode = FAKE_MODE_NO_INPUTS;
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_ERR_INVALID_FORMAT, "info: rejects a model without inputs");
    g_fake_mode = FAKE_MODE_BAD_BYTES;
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_ERR_INVALID_FORMAT, "info: rejects a byte size that contradicts the element count");
    g_fake_mode = FAKE_MODE_BAD_RANK;
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_ERR_INVALID_FORMAT, "info: rejects a rank above the maximum");
    g_fake_mode = FAKE_MODE_ZERO_ELEMS;
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_ERR_INVALID_FORMAT, "info: rejects an empty tensor");
    g_fake_mode = FAKE_MODE_DIMS_MISMATCH;
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_ERR_INVALID_FORMAT, "info: rejects dimensions that contradict the element count");
    g_fake_mode = FAKE_MODE_OK;
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_OK, "info: accepts a consistent model again");

    unloads_before = g_fake_unloads;
    sne_adapter_destroy(adapter);
    adapter = NULL;
    check(g_fake_unloads == unloads_before + 1, "destroy: unloads a loaded adapter exactly once");
    sne_adapter_destroy(NULL);
    check(g_fake_unloads == unloads_before + 1, "destroy: accepts NULL without unloading");

    bad_ops = g_fake_ops;
    bad_ops.context_size = 0u;
    check(sne_adapter_register(SNE_BACKEND_LITERT, &bad_ops) == SNE_OK, "create: a context free backend registers");
    check(sne_adapter_create(SNE_BACKEND_LITERT, &adapter) == SNE_OK, "create: builds a context free adapter");
    check(sne_adapter_load(adapter, "models/fake.sne") == SNE_ERR_NULL_PTR, "load: a context free backend receives NULL");
    sne_adapter_destroy(adapter);
    adapter = NULL;

    /*
     * Stage 6.16 - the shape a caller hands to the typed run.
     *
     * The fake model declares its first input as [1,2] and its output as
     * [1]. Every check below runs on the same adapter, so the block adds
     * fifteen checks whatever the machine has.
     */
    {
        SneTensorSpec in_spec;
        SneTensorSpec out_spec;
        float         in_vals[2];
        float         out_vals[1];

        in_vals[0]  = 1.0f;
        in_vals[1]  = 2.0f;
        out_vals[0] = -5.0f;

        check(sne_adapter_register(SNE_BACKEND_NATIVE, &g_fake_ops) == SNE_OK,
              "shape: the fake table registers");
        check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_OK && adapter != NULL,
              "shape: the fake adapter is built");
        check(sne_adapter_load(adapter, "models/fake.sne") == SNE_OK,
              "shape: the fake model loads");
        check(sne_adapter_info(adapter, &info) == SNE_OK && info.inputs[0].rank == 2u &&
              info.inputs[0].dims[0] == 1 && info.inputs[0].dims[1] == 2,
              "shape: the first input is one by two");

        in_spec  = info.inputs[0];
        out_spec = info.outputs[0];

        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_OK &&
              fabs((double)out_vals[0] - 5.0) < 1e-6,
              "shape: the typed run reaches the backend");

        out_vals[0] = -5.0f;
        in_spec = info.inputs[0];
        in_spec.dims[0] = 2;
        in_spec.dims[1] = 1;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_INVALID_FORMAT &&
              out_vals[0] == -5.0f,
              "shape: a swapped axis is refused");

        in_spec = info.inputs[0];
        in_spec.rank = 1u;
        in_spec.dims[0] = 2;
        in_spec.dims[1] = 0;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_INVALID_FORMAT,
              "shape: a rank mismatch is refused");

        in_spec = info.inputs[0];
        in_spec.rank = (uint32_t)SNE_ADAPTER_MAX_DIMS + 1u;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_INVALID_FORMAT,
              "shape: a rank past the cap is refused");

        in_spec = info.inputs[0];
        in_spec.dims[1] = 0;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_INVALID_FORMAT,
              "shape: a zero axis is refused");

        in_spec = info.inputs[0];
        in_spec.dims[1] = -2;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_INVALID_FORMAT,
              "shape: a negative axis is refused");

        in_spec = info.inputs[0];
        in_spec.elem_count = 0u;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_OUT_OF_RANGE,
              "shape: a zero element count is refused");

        in_spec = info.inputs[0];
        in_spec.byte_size = 0u;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_INVALID_FORMAT,
              "shape: a zero byte size is refused");

        in_spec = info.inputs[0];
        in_spec.dtype = SNE_DTYPE_UNKNOWN;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_INVALID_FORMAT,
              "shape: an unknown type is refused");

        in_spec = info.inputs[0];
        out_spec = info.outputs[0];
        out_spec.rank = 2u;
        out_spec.dims[0] = 1;
        out_spec.dims[1] = 1;
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_ERR_INVALID_FORMAT,
              "shape: an output rank mismatch is refused");

        in_spec  = info.inputs[0];
        out_spec = info.outputs[0];
        check(sne_adapter_run_spec(adapter, &in_spec, in_vals, &out_spec, out_vals) == SNE_OK &&
              fabs((double)out_vals[0] - 5.0) < 1e-6,
              "shape: the refused runs left the model usable");

        sne_adapter_destroy(adapter);
        adapter = NULL;
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
