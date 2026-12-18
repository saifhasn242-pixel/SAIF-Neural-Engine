#include <stdio.h>
#include <string.h>

#include "ai/backend_native.h"
#include "ai/backend_onnx.h"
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

int main(void)
{
    SneModelAdapter *adapter = NULL;
    const char *name;

    printf("=== Running ONNX Seam Unit Tests ===\n");

    check(sne_backend_onnx_compiled() == 0, "onnx: the default build has no onnxruntime");
    check(sne_backend_onnx_ops() == NULL, "onnx: the default build exposes no table");

    sne_adapter_reset_registry();
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: the registry starts empty");
    check(sne_backend_onnx_register() == SNE_ERR_INVALID_ARG, "onnx: registering without the library is refused");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: a refused registration stores nothing");
    check(sne_backend_onnx_register() == SNE_ERR_INVALID_ARG, "onnx: the refusal is stable");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "onnx: the second refusal stores nothing either");

    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_ERR_INVALID_ARG, "create: rejects the unregistered onnx backend");
    check(adapter == NULL, "create: leaves the out pointer NULL");
    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, NULL) == SNE_ERR_NULL_PTR, "create: rejects a NULL out pointer");

    name = sne_adapter_backend_name(SNE_BACKEND_ONNXRUNTIME);
    check(name != NULL, "names: the onnx kind is named without a backend");
    check(name != NULL && strcmp(name, "unknown") != 0, "names: the onnx kind is not reported as unknown");

    check(sne_backend_native_register() == SNE_OK, "native: registers alongside");
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) != NULL, "native: is visible");
    check(sne_adapter_lookup(SNE_BACKEND_ONNXRUNTIME) == NULL, "native: does not make onnx visible");
    check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_OK, "native: still builds an adapter");
    check(adapter != NULL, "native: the adapter is not NULL");
    check(sne_adapter_create(SNE_BACKEND_ONNXRUNTIME, &adapter) == SNE_ERR_INVALID_ARG, "onnx: still refused while native is present");

    sne_adapter_destroy(adapter);
    adapter = NULL;
    check(sne_adapter_create(SNE_BACKEND_NATIVE, &adapter) == SNE_OK, "native: rebuilds after destroy");
    sne_adapter_destroy(adapter);
    adapter = NULL;

    sne_adapter_reset_registry();
    check(sne_adapter_lookup(SNE_BACKEND_NATIVE) == NULL, "reset: clears the native backend too");
    check(sne_backend_onnx_register() == SNE_ERR_INVALID_ARG, "onnx: still refused on an empty registry");

    check(SNE_ADAPTER_ABI_VERSION == 1u, "abi: the adapter version is one");
    check(SNE_BACKEND_ONNXRUNTIME == 2, "kind: onnxruntime is two");

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
