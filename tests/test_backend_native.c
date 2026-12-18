#include <math.h>
#include <stdio.h>
#include <string.h>

#include "ai/backend_native.h"
#include "ai/model_adapter.h"
#include "ai/neural_network.h"
#include "ai/serialize.h"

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

static double sigmoid_of(double z)
{
    return 1.0 / (1.0 + exp(-z));
}

static int close_to(float got, double want)
{
    return fabs((double)got - want) < 1e-6;
}

static SneStatus write_single_layer(const char *path)
{
    size_t sizes[2];
    ActivationType acts[1];
    Network net;
    SneStatus status;

    sizes[0] = 2u;
    sizes[1] = 1u;
    acts[0] = ACT_SIGMOID;
    status = sne_network_create(sizes, acts, 1u, &net);
    if (status != SNE_OK) {
        return status;
    }
    status = sne_network_set_weight(&net, 0u, 0u, 0u, 1.0);
    if (status == SNE_OK) {
        status = sne_network_set_weight(&net, 0u, 0u, 1u, 1.0);
    }
    if (status == SNE_OK) {
        status = sne_network_save(&net, path);
    }
    sne_network_destroy(&net);
    return status;
}

static SneStatus write_two_layer(const char *path)
{
    size_t sizes[3];
    ActivationType acts[2];
    Network net;
    SneStatus status;

    sizes[0] = 2u;
    sizes[1] = 2u;
    sizes[2] = 1u;
    acts[0] = ACT_SIGMOID;
    acts[1] = ACT_SIGMOID;
    status = sne_network_create(sizes, acts, 2u, &net);
    if (status != SNE_OK) {
        return status;
    }
    status = sne_network_set_weight(&net, 0u, 0u, 0u, 1.0);
    if (status == SNE_OK) {
        status = sne_network_set_weight(&net, 0u, 0u, 1u, 0.0);
    }
    if (status == SNE_OK) {
        status = sne_network_set_weight(&net, 0u, 1u, 0u, 0.0);
    }
    if (status == SNE_OK) {
        status = sne_network_set_weight(&net, 0u, 1u, 1u, 1.0);
    }
    if (status == SNE_OK) {
        status = sne_network_set_weight(&net, 1u, 0u, 0u, 1.0);
    }
    if (status == SNE_OK) {
        status = sne_network_set_weight(&net, 1u, 0u, 1u, 1.0);
    }
    if (status == SNE_OK) {
        status = sne_network_save(&net, path);
    }
    sne_network_destroy(&net);
    return status;
}

static SneStatus write_bad_magic(const char *path)
{
    FILE *handle;
    unsigned char bytes[16];
    size_t written;

    memset(bytes, 0, sizeof(bytes));
    bytes[0] = 'X';
    bytes[1] = 'X';
    bytes[2] = 'X';
    bytes[3] = 'X';
    handle = fopen(path, "wb");
    if (handle == NULL) {
        return SNE_ERR_FILE_IO;
    }
    written = fwrite(bytes, 1u, sizeof(bytes), handle);
    fclose(handle);
    if (written != sizeof(bytes)) {
        return SNE_ERR_FILE_IO;
    }
    return SNE_OK;
}

int main(void)
{
    SneModelAdapter *adapter = NULL;
    SneModelInfo info;
    SneStatus status;
    float in2[2];
    float out1[1];
    double expected;

    printf("=== Running Native Backend Unit Tests ===\n");

    sne_adapter_reset_registry();
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) == NULL, "native: the registry starts empty");
    check(sne_backend_native_register() == SNE_OK, "native: the backend registers");
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) != NULL, "native: the backend becomes visible");
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE)->context_size > 0u, "native: the table declares a context");
    check(sne_backend_native_ops()->backend_name != NULL &&
          strcmp(sne_backend_native_ops()->backend_name(NULL), "native") == 0,
          "native: the table names the backend");
    check(sne_backend_native_register() == SNE_OK, "native: re-registering succeeds");

    check(write_single_layer("test_native_tmp.sne") == SNE_OK, "model: the single layer model is written");
    check(write_two_layer("test_native_two.sne") == SNE_OK, "model: the two layer model is written");
    check(write_bad_magic("test_native_bad.sne") == SNE_OK, "model: the corrupt model is written");

    check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_OK, "create: builds a native adapter");
    check(sne_adapter_load(adapter, NULL) == SNE_ERR_NULL_PTR, "load: rejects a NULL path");
    check(sne_adapter_load(adapter, "test_native_missing.sne") == SNE_ERR_FILE_IO, "load: reports a missing file");
    check(sne_adapter_info(adapter, &info) == SNE_ERR_INVALID_ARG, "info: is unavailable before load");
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_ERR_INVALID_ARG, "run: is unavailable before load");
    check(sne_adapter_load(adapter, "test_native_tmp.sne") == SNE_OK, "load: accepts a saved model");

    check(sne_adapter_info(adapter, &info) == SNE_OK, "info: is available after load");
    check(info.input_count == 1u, "info: reports one input");
    check(info.output_count == 1u, "info: reports one output");
    check(info.inputs[0].elem_count == 2u, "info: the input holds two elements");
    check(info.inputs[0].byte_size == 8u, "info: the input holds eight bytes");
    check(info.inputs[0].rank == 2u, "info: the input is a rank two tensor");
    check(info.inputs[0].dims[0] == 1 && info.inputs[0].dims[1] == 2, "info: the input dimensions are one by two");
    check(info.outputs[0].elem_count == 1u, "info: the output holds one element");
    check(info.outputs[0].byte_size == 4u, "info: the output holds four bytes");
    check(info.parameter_count == 3u, "info: the parameter count is three");
    check(info.backend == SNE_BACKEND_NATIVE, "info: the backend kind is native");
    check(info.abi_version == SNE_ADAPTER_ABI_VERSION, "info: the abi version matches");
    check(strcmp(info.inputs[0].name, "input") == 0, "info: the input is named");
    check(strcmp(info.outputs[0].name, "output") == 0, "info: the output is named");

    in2[0] = 1.0f;
    in2[1] = 0.0f;
    out1[0] = -1.0f;
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_OK, "run: executes the first corner");
    check(close_to(out1[0], sigmoid_of(1.0)), "run: the first corner matches sigmoid of one");
    in2[0] = 0.0f;
    in2[1] = 0.0f;
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_OK && close_to(out1[0], 0.5), "run: the second corner is one half");
    in2[0] = 0.0f;
    in2[1] = 1.0f;
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_OK && close_to(out1[0], sigmoid_of(1.0)), "run: the third corner matches sigmoid of one");
    in2[0] = 1.0f;
    in2[1] = 1.0f;
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_OK && close_to(out1[0], sigmoid_of(2.0)), "run: the fourth corner matches sigmoid of two");
    check(sne_adapter_run(adapter, in2, 3u, out1, 1u) == SNE_ERR_OUT_OF_RANGE, "run: rejects a longer input");
    check(sne_adapter_run(adapter, in2, 2u, out1, 2u) == SNE_ERR_OUT_OF_RANGE, "run: rejects a longer output");
    check(sne_adapter_run(adapter, NULL, 2u, out1, 1u) == SNE_ERR_NULL_PTR, "run: rejects a NULL input");

    check(sne_adapter_load(adapter, "test_native_bad.sne") == SNE_ERR_INVALID_FORMAT, "load: rejects a corrupt model");
    check(sne_adapter_info(adapter, &info) == SNE_ERR_INVALID_ARG, "load: a corrupt model leaves the adapter unloaded");
    check(sne_adapter_load(adapter, "test_native_tmp.sne") == SNE_OK, "load: recovers after a corrupt model");
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_OK, "run: works again after recovery");

    sne_adapter_destroy(adapter);
    adapter = NULL;
    check(1, "destroy: accepts a loaded adapter");
    check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_OK, "create: builds a fresh adapter after destroy");
    check(sne_adapter_load(adapter, "test_native_two.sne") == SNE_OK, "load: accepts a two layer model");
    check(sne_adapter_info(adapter, &info) == SNE_OK && info.parameter_count == 9u, "info: the two layer parameter count is nine");
    in2[0] = 1.0f;
    in2[1] = 0.0f;
    out1[0] = -1.0f;
    check(sne_adapter_run(adapter, in2, 2u, out1, 1u) == SNE_OK, "run: the two layer model executes");
    expected = sigmoid_of(sigmoid_of(1.0) + 0.5);
    check(close_to(out1[0], expected), "run: the two layer value matches the manual sigmoid");
    sne_adapter_destroy(adapter);
    adapter = NULL;
    check(1, "destroy: releases the two layer adapter");

    remove("test_native_tmp.sne");
    remove("test_native_two.sne");
    remove("test_native_bad.sne");

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
