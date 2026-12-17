#include "ai/neural_network.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int tests_passed = 0;

static void check(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "[FAIL] %s\n", message);
        exit(EXIT_FAILURE);
    }
    printf("[PASS] %s\n", message);
    ++tests_passed;
}

static int layer_is_zeroed(const Layer *layer)
{
    size_t i = 0U;
    size_t weight_count = layer->output_size * layer->input_size;

    for (i = 0U; i < weight_count; ++i) {
        if (layer->weights[i] != 0.0) {
            return 0;
        }
    }

    for (i = 0U; i < layer->output_size; ++i) {
        if (layer->biases[i] != 0.0 || layer->z[i] != 0.0 ||
            layer->a[i] != 0.0 || layer->delta[i] != 0.0) {
            return 0;
        }
    }

    return 1;
}

static void test_create_and_destroy(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network net;
    Layer dummy;
    int allocated = 1;
    int zeroed = 1;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK,
          "create: builds a 2 -> 3 -> 1 network");
    check(net.num_layers == 2U, "create: num_layers is 2");
    check(net.layers != NULL, "create: the layer array is allocated");
    check(net.layers[0].input_size == 2U && net.layers[0].output_size == 3U,
          "create: layer 0 is 2 -> 3");
    check(net.layers[1].input_size == 3U && net.layers[1].output_size == 1U,
          "create: layer 1 is 3 -> 1");
    check(net.layers[0].act_type == ACT_RELU && net.layers[1].act_type == ACT_SIGMOID,
          "create: activation types are stored per layer");

    if (net.layers[0].weights == NULL || net.layers[0].biases == NULL ||
        net.layers[0].z == NULL || net.layers[0].a == NULL ||
        net.layers[0].delta == NULL || net.layers[1].weights == NULL ||
        net.layers[1].biases == NULL || net.layers[1].z == NULL ||
        net.layers[1].a == NULL || net.layers[1].delta == NULL) {
        allocated = 0;
    }
    check(allocated, "create: every buffer is allocated");

    if (!layer_is_zeroed(&net.layers[0]) || !layer_is_zeroed(&net.layers[1])) {
        zeroed = 0;
    }
    check(zeroed, "create: every buffer is zero-initialized");
    check(sne_network_param_count(&net) == 13U, "param_count: 13 weights and biases");
    check(sne_network_validate(&net) == SNE_OK, "validate: a fresh network is valid");

    sne_network_destroy(&net);
    check(net.num_layers == 0U && net.layers == NULL, "destroy: clears the network");

    sne_network_destroy(&net);
    check(1, "destroy: a second destroy is safe");
    sne_network_destroy(NULL);
    check(1, "destroy: destroy(NULL) is safe");

    dummy.input_size = 1U;
    dummy.output_size = 1U;
    dummy.act_type = ACT_RELU;
    dummy.weights = NULL;
    dummy.biases = NULL;
    dummy.z = NULL;
    dummy.a = NULL;
    dummy.delta = NULL;
    net.num_layers = 7U;
    net.layers = &dummy;

    check(sne_network_create(sizes, acts, 0U, &net) == SNE_ERR_INVALID_ARG,
          "create: rejects zero layers");
    check(net.num_layers == 0U && net.layers == NULL,
          "create: zeroes the output network before failing");
}

static void test_create_rejects(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    const size_t zero_mid[3] = {2U, 0U, 1U};
    const size_t huge[2] = {SIZE_MAX, 2U};
    const ActivationType bad_act[1] = {(ActivationType)99};
    const ActivationType one_act[1] = {ACT_SIGMOID};
    Network net;

    check(sne_network_create(NULL, acts, 2U, &net) == SNE_ERR_NULL_PTR,
          "create: rejects NULL layer_sizes");
    check(sne_network_create(sizes, NULL, 2U, &net) == SNE_ERR_NULL_PTR,
          "create: rejects NULL acts");
    check(sne_network_create(sizes, acts, 2U, NULL) == SNE_ERR_NULL_PTR,
          "create: rejects NULL out_network");
    check(sne_network_create(zero_mid, acts, 2U, &net) == SNE_ERR_INVALID_ARG,
          "create: rejects a zero layer size");
    check(sne_network_create(sizes, bad_act, 1U, &net) == SNE_ERR_INVALID_ARG,
          "create: rejects an unknown activation");
    check(sne_network_create(huge, one_act, 1U, &net) == SNE_ERR_OVERFLOW,
          "create: rejects size_t overflow in output * input");
    check(net.num_layers == 0U && net.layers == NULL,
          "create: overflow leaves the output network zeroed");
}

static void test_accessors(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network net;
    sne_real value = -1.0;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK,
          "accessor: network created");
    check(sne_network_set_weight(&net, 0U, 2U, 1U, 0.75) == SNE_OK,
          "set_weight: stores a weight");
    check(net.layers[0].weights[2U * 2U + 1U] == 0.75,
          "set_weight: writes the row-major slot out * input_size + in");
    check(sne_network_get_weight(&net, 0U, 2U, 1U, &value) == SNE_OK && value == 0.75,
          "get_weight: reads the weight back");
    check(sne_network_get_weight(&net, 1U, 0U, 2U, &value) == SNE_OK && value == 0.0,
          "get_weight: an untouched weight is zero");
    check(sne_network_get_weight(&net, 2U, 0U, 0U, &value) == SNE_ERR_OUT_OF_RANGE,
          "get_weight: rejects an out-of-range layer");
    check(sne_network_get_weight(&net, 0U, 3U, 0U, &value) == SNE_ERR_OUT_OF_RANGE,
          "get_weight: rejects an out-of-range output index");
    check(sne_network_get_weight(&net, 0U, 0U, 2U, &value) == SNE_ERR_OUT_OF_RANGE,
          "get_weight: rejects an out-of-range input index");
    check(sne_network_get_weight(&net, 0U, 0U, 0U, NULL) == SNE_ERR_NULL_PTR,
          "get_weight: rejects a NULL out_value");
    check(sne_network_get_weight(NULL, 0U, 0U, 0U, &value) == SNE_ERR_NULL_PTR,
          "get_weight: rejects a NULL network");
    check(sne_network_set_weight(&net, 0U, 3U, 0U, 1.0) == SNE_ERR_OUT_OF_RANGE,
          "set_weight: rejects an out-of-range output index");
    check(sne_network_set_weight(NULL, 0U, 0U, 0U, 1.0) == SNE_ERR_NULL_PTR,
          "set_weight: rejects a NULL network");

    sne_network_destroy(&net);
}

static void test_validate(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network net;
    Network zeroed;
    sne_real *saved = NULL;

    zeroed.num_layers = 0U;
    zeroed.layers = NULL;

    check(sne_network_validate(NULL) == SNE_ERR_NULL_PTR, "validate: rejects NULL");
    check(sne_network_validate(&zeroed) == SNE_ERR_INVALID_ARG,
          "validate: rejects a zeroed network");
    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK,
          "validate: network created");
    check(sne_network_validate(&net) == SNE_OK,
          "validate: accepts a well-formed network");

    saved = net.layers[0].weights;
    net.layers[0].weights = NULL;
    check(sne_network_validate(&net) == SNE_ERR_NULL_PTR,
          "validate: rejects a missing weight buffer");
    net.layers[0].weights = saved;

    net.layers[0].act_type = (ActivationType)42;
    check(sne_network_validate(&net) == SNE_ERR_INVALID_ARG,
          "validate: rejects an unknown activation");
    net.layers[0].act_type = ACT_RELU;

    net.layers[1].input_size = 0U;
    check(sne_network_validate(&net) == SNE_ERR_INVALID_ARG,
          "validate: rejects a zero layer size");
    net.layers[1].input_size = 3U;

    check(sne_network_validate(&net) == SNE_OK,
          "validate: the repaired network is valid again");

    sne_network_destroy(&net);
}

static void test_single_layer(void)
{
    const size_t sizes[2] = {1U, 1U};
    const ActivationType acts[1] = {ACT_SIGMOID};
    Network net;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK,
          "single: one 1 -> 1 layer");
    check(net.num_layers == 1U, "single: num_layers is 1");
    check(sne_network_param_count(&net) == 2U, "single: one weight and one bias");
    check(sne_network_param_count(NULL) == 0U, "param_count: NULL network returns 0");

    sne_network_destroy(&net);
}

int main(void)
{
    printf("=== Running Neural Network Core Unit Tests ===\n");
    test_create_and_destroy();
    test_create_rejects();
    test_accessors();
    test_validate();
    test_single_layer();
    printf("=== All Neural Network Core Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
