#include "ai/init.h"
#include "ai/forward.h"
#include <math.h>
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

static int weights_inside(const Network *net, InitScheme scheme)
{
    size_t i = 0U;

    for (i = 0U; i < net->num_layers; ++i) {
        const Layer *layer = &net->layers[i];
        size_t weight_count = layer->output_size * layer->input_size;
        size_t k = 0U;
        sne_real limit = 0.0;

        if (sne_init_limit(scheme, layer->input_size, layer->output_size, &limit) != SNE_OK) {
            return 0;
        }

        for (k = 0U; k < weight_count; ++k) {
            if (!(fabs(layer->weights[k]) < limit)) {
                return 0;
            }
        }
    }

    return 1;
}

static int any_weight_nonzero(const Network *net)
{
    size_t i = 0U;

    for (i = 0U; i < net->num_layers; ++i) {
        const Layer *layer = &net->layers[i];
        size_t weight_count = layer->output_size * layer->input_size;
        size_t k = 0U;

        for (k = 0U; k < weight_count; ++k) {
            if (layer->weights[k] != 0.0) {
                return 1;
            }
        }
    }

    return 0;
}

static int both_signs(const Network *net)
{
    size_t i = 0U;
    int positive = 0;
    int negative = 0;

    for (i = 0U; i < net->num_layers; ++i) {
        const Layer *layer = &net->layers[i];
        size_t weight_count = layer->output_size * layer->input_size;
        size_t k = 0U;

        for (k = 0U; k < weight_count; ++k) {
            if (layer->weights[k] > 0.0) {
                positive = 1;
            }
            if (layer->weights[k] < 0.0) {
                negative = 1;
            }
        }
    }

    return positive && negative;
}

static int biases_zero(const Network *net)
{
    size_t i = 0U;

    for (i = 0U; i < net->num_layers; ++i) {
        const Layer *layer = &net->layers[i];
        size_t k = 0U;

        for (k = 0U; k < layer->output_size; ++k) {
            if (layer->biases[k] != 0.0) {
                return 0;
            }
        }
    }

    return 1;
}

static int state_zero(const Network *net)
{
    size_t i = 0U;

    for (i = 0U; i < net->num_layers; ++i) {
        const Layer *layer = &net->layers[i];
        size_t k = 0U;

        for (k = 0U; k < layer->output_size; ++k) {
            if (layer->z[k] != 0.0 || layer->a[k] != 0.0 || layer->delta[k] != 0.0) {
                return 0;
            }
        }
    }

    return 1;
}

static int same_weights(const Network *left, const Network *right)
{
    size_t i = 0U;

    if (left->num_layers != right->num_layers) {
        return 0;
    }

    for (i = 0U; i < left->num_layers; ++i) {
        const Layer *a = &left->layers[i];
        const Layer *b = &right->layers[i];
        size_t weight_count = a->output_size * a->input_size;
        size_t k = 0U;

        if (weight_count != b->output_size * b->input_size) {
            return 0;
        }

        for (k = 0U; k < weight_count; ++k) {
            if (a->weights[k] != b->weights[k]) {
                return 0;
            }
        }
    }

    return 1;
}

static void test_scheme(void)
{
    check(sne_init_scheme_is_valid(INIT_XAVIER_UNIFORM) == SNE_OK,
          "scheme: xavier uniform is known");
    check(sne_init_scheme_is_valid(INIT_HE_UNIFORM) == SNE_OK,
          "scheme: he uniform is known");
    check(sne_init_scheme_is_valid((InitScheme)7) == SNE_ERR_INVALID_ARG,
          "scheme: rejects an unknown scheme");
}

static void test_limit(void)
{
    sne_real limit = 0.0;

    check(sne_init_limit(INIT_XAVIER_UNIFORM, 2U, 3U, &limit) == SNE_OK &&
          fabs(limit - sqrt(6.0 / 5.0)) < 1e-12,
          "limit: xavier on fan_in 2 and fan_out 3 is sqrt(6/5)");
    check(sne_init_limit(INIT_HE_UNIFORM, 3U, 1U, &limit) == SNE_OK &&
          fabs(limit - sqrt(2.0)) < 1e-12,
          "limit: he on fan_in 3 is sqrt(2)");
    check(sne_init_limit(INIT_XAVIER_UNIFORM, 0U, 3U, &limit) == SNE_ERR_INVALID_ARG,
          "limit: rejects a zero fan_in");
    check(sne_init_limit(INIT_XAVIER_UNIFORM, 2U, 3U, NULL) == SNE_ERR_NULL_PTR,
          "limit: rejects a NULL out_limit");
    check(sne_init_limit((InitScheme)9, 2U, 3U, &limit) == SNE_ERR_INVALID_ARG,
          "limit: rejects an unknown scheme");
    check(sne_init_limit(INIT_XAVIER_UNIFORM, SIZE_MAX, 2U, &limit) == SNE_ERR_OVERFLOW,
          "limit: rejects size_t overflow in fan_in + fan_out");
}

static void test_xavier(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network net;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK,
          "xavier: network created");
    check(sne_network_init_xavier(&net, 12345U) == SNE_OK,
          "xavier: initialization succeeds");
    check(weights_inside(&net, INIT_XAVIER_UNIFORM),
          "xavier: every weight is inside its layer limit");
    check(any_weight_nonzero(&net), "xavier: at least one weight is non-zero");
    check(biases_zero(&net), "xavier: every bias is zero");
    check(state_zero(&net), "xavier: z, a and delta are zeroed");
    check(sne_network_validate(&net) == SNE_OK && both_signs(&net),
          "xavier: the network stays valid and uses both signs");

    sne_network_destroy(&net);
}

static void test_determinism(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network first;
    Network second;
    Network other;
    Network zero_seed;

    check(sne_network_create(sizes, acts, 2U, &first) == SNE_OK &&
          sne_network_create(sizes, acts, 2U, &second) == SNE_OK &&
          sne_network_create(sizes, acts, 2U, &other) == SNE_OK &&
          sne_network_create(sizes, acts, 2U, &zero_seed) == SNE_OK,
          "determinism: four networks created");

    (void)sne_network_init_xavier(&first, 12345U);
    (void)sne_network_init_xavier(&second, 12345U);
    (void)sne_network_init_xavier(&other, 12346U);
    (void)sne_network_init_xavier(&zero_seed, 0U);

    check(same_weights(&first, &second), "determinism: the same seed gives the same weights");
    check(!same_weights(&first, &other), "determinism: a different seed gives different weights");
    check(any_weight_nonzero(&zero_seed), "determinism: seed 0 still produces weights");
    check(weights_inside(&zero_seed, INIT_XAVIER_UNIFORM),
          "determinism: seed 0 stays inside the limit");

    sne_network_destroy(&first);
    sne_network_destroy(&second);
    sne_network_destroy(&other);
    sne_network_destroy(&zero_seed);
}

static void test_he(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network net;
    sne_real he_limit = 0.0;
    sne_real xavier_limit = 0.0;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK &&
          sne_network_init_he(&net, 12345U) == SNE_OK,
          "he: initialization succeeds");
    check(weights_inside(&net, INIT_HE_UNIFORM), "he: every weight is inside its layer limit");
    check(sne_init_limit(INIT_HE_UNIFORM, 2U, 3U, &he_limit) == SNE_OK &&
          sne_init_limit(INIT_XAVIER_UNIFORM, 2U, 3U, &xavier_limit) == SNE_OK &&
          he_limit > xavier_limit,
          "he: the layer 0 limit is wider than xavier");

    sne_network_destroy(&net);
}

static void test_wrappers(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network direct;
    Network wrapped;

    check(sne_network_create(sizes, acts, 2U, &direct) == SNE_OK &&
          sne_network_create(sizes, acts, 2U, &wrapped) == SNE_OK,
          "wrappers: two networks created");
    (void)sne_network_init(&direct, INIT_XAVIER_UNIFORM, 99U);
    (void)sne_network_init_xavier(&wrapped, 99U);
    check(same_weights(&direct, &wrapped), "wrappers: xavier matches the generic call");

    (void)sne_network_init(&direct, INIT_HE_UNIFORM, 99U);
    (void)sne_network_init_he(&wrapped, 99U);
    check(same_weights(&direct, &wrapped), "wrappers: he matches the generic call");

    sne_network_destroy(&direct);
    sne_network_destroy(&wrapped);
}

static void test_rejects(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network net;
    Network zeroed;
    sne_real *original = NULL;
    sne_real saved[6];
    size_t k = 0U;
    int untouched = 1;

    zeroed.num_layers = 0U;
    zeroed.layers = NULL;

    check(sne_network_init(NULL, INIT_XAVIER_UNIFORM, 1U) == SNE_ERR_NULL_PTR,
          "init: rejects a NULL network");
    check(sne_network_init(&zeroed, (InitScheme)5, 1U) == SNE_ERR_INVALID_ARG,
          "init: rejects an unknown scheme");
    check(sne_network_init(&zeroed, INIT_XAVIER_UNIFORM, 1U) == SNE_ERR_INVALID_ARG,
          "init: rejects a zeroed network");

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK &&
          sne_network_init_xavier(&net, 7U) == SNE_OK,
          "init: network prepared for the failure injection");

    original = net.layers[0].weights;
    for (k = 0U; k < 6U; ++k) {
        saved[k] = original[k];
    }

    net.layers[0].weights = NULL;
    check(sne_network_init_xavier(&net, 7U) == SNE_ERR_NULL_PTR,
          "init: rejects a network with a missing weight buffer");

    net.layers[0].weights = original;
    for (k = 0U; k < 6U; ++k) {
        if (original[k] != saved[k]) {
            untouched = 0;
        }
    }
    check(untouched, "init: a rejected network keeps its weights");

    sne_network_destroy(&net);
}

static void test_spread(void)
{
    const size_t sizes[3] = {8U, 16U, 4U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    Network net;
    sne_real sum = 0.0;
    sne_real limit = 0.0;
    size_t count = 0U;
    size_t i = 0U;
    size_t k = 0U;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK &&
          sne_network_init_xavier(&net, 2026U) == SNE_OK,
          "spread: a 8 -> 16 -> 4 network is initialized");

    for (i = 0U; i < net.num_layers; ++i) {
        const Layer *layer = &net.layers[i];
        size_t weight_count = layer->output_size * layer->input_size;

        for (k = 0U; k < weight_count; ++k) {
            sum += layer->weights[k];
            ++count;
        }
    }

    (void)sne_init_limit(INIT_XAVIER_UNIFORM, 8U, 16U, &limit);

    check(count == 192U, "spread: 192 weights were drawn");
    check(fabs(sum / (sne_real)count) < 0.25 * limit,
          "spread: the mean weight is close to zero");

    sne_network_destroy(&net);
}

static void test_forward(void)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    const sne_real input[2] = {1.0, 0.0};
    Network first;
    Network second;
    const sne_real *values = NULL;
    const sne_real *again = NULL;
    size_t count = 0U;
    size_t count_again = 0U;

    check(sne_network_create(sizes, acts, 2U, &first) == SNE_OK &&
          sne_network_create(sizes, acts, 2U, &second) == SNE_OK &&
          sne_network_init_xavier(&first, 12345U) == SNE_OK &&
          sne_network_init_xavier(&second, 12345U) == SNE_OK,
          "forward: two identically seeded networks are initialized");
    check(sne_network_forward(&first, input, 2U) == SNE_OK &&
          sne_network_output(&first, &values, &count) == SNE_OK,
          "forward: an initialized network runs");
    check(count == 1U && values != NULL && isfinite(values[0]) &&
          values[0] > 0.0 && values[0] < 1.0,
          "forward: the sigmoid output is a finite probability");
    check(sne_network_forward(&second, input, 2U) == SNE_OK &&
          sne_network_output(&second, &again, &count_again) == SNE_OK &&
          count_again == 1U && again[0] == values[0],
          "forward: the same seed reproduces the same output");

    sne_network_destroy(&first);
    sne_network_destroy(&second);
}

static void test_single(void)
{
    const size_t sizes[2] = {1U, 1U};
    const ActivationType acts[1] = {ACT_SIGMOID};
    Network net;
    sne_real limit = 0.0;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK &&
          sne_network_init_xavier(&net, 7U) == SNE_OK &&
          sne_network_param_count(&net) == 2U,
          "single: one 1 -> 1 layer is initialized");
    check(sne_init_limit(INIT_XAVIER_UNIFORM, 1U, 1U, &limit) == SNE_OK &&
          fabs(net.layers[0].weights[0]) < limit &&
          net.layers[0].biases[0] == 0.0,
          "single: the single weight is inside the limit and the bias is zero");

    sne_network_destroy(&net);
}

int main(void)
{
    printf("=== Running Parameter Initialization Unit Tests ===\n");
    test_scheme();
    test_limit();
    test_xavier();
    test_determinism();
    test_he();
    test_wrappers();
    test_rejects();
    test_spread();
    test_forward();
    test_single();
    printf("=== All Parameter Initialization Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
