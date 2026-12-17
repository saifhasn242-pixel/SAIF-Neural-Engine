#include "ai/forward.h"
#include "ai/neural_network.h"
#include "core/math_ops.h"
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

static sne_real sig(sne_real z)
{
    return 1.0 / (1.0 + exp(-z));
}

static void test_single_layer(void)
{
    const size_t sizes[2] = {2U, 1U};
    const ActivationType acts[1] = {ACT_RELU};
    const sne_real input[2] = {3.0, 4.0};
    Network net;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK,
          "single: network created");
    check(sne_network_set_weight(&net, 0U, 0U, 0U, 1.0) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 0U, 1U, 2.0) == SNE_OK,
          "single: weights stored");
    net.layers[0].biases[0] = 0.5;

    check(sne_network_forward(&net, input, 2U) == SNE_OK,
          "single: forward succeeds");
    check(sne_almost_equal(net.layers[0].z[0], 11.5, 1e-12),
          "single: z is the weighted sum plus the bias");
    check(sne_almost_equal(net.layers[0].a[0], 11.5, 1e-12),
          "single: relu passes a positive z");

    net.layers[0].weights[0] = -1.0;
    net.layers[0].weights[1] = -1.0;
    net.layers[0].biases[0] = 0.0;

    check(sne_network_forward(&net, input, 2U) == SNE_OK &&
          sne_almost_equal(net.layers[0].z[0], -7.0, 1e-12),
          "single: a negative z is stored unchanged");
    check(sne_almost_equal(net.layers[0].a[0], 0.0, 1e-12),
          "single: relu clamps a negative z to zero");

    sne_network_destroy(&net);
}

static void test_two_layers(void)
{
    const size_t sizes[3] = {2U, 2U, 1U};
    const ActivationType acts[2] = {ACT_SIGMOID, ACT_SIGMOID};
    const sne_real input[2] = {1.0, -1.0};
    Network net;
    sne_real expected_z1 = 0.0;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK,
          "two layers: network created");

    (void)sne_network_set_weight(&net, 0U, 0U, 0U, 0.1);
    (void)sne_network_set_weight(&net, 0U, 0U, 1U, 0.2);
    (void)sne_network_set_weight(&net, 0U, 1U, 0U, 0.3);
    (void)sne_network_set_weight(&net, 0U, 1U, 1U, 0.4);
    (void)sne_network_set_weight(&net, 1U, 0U, 0U, 0.5);
    (void)sne_network_set_weight(&net, 1U, 0U, 1U, 0.6);
    net.layers[0].biases[0] = 0.05;
    net.layers[0].biases[1] = -0.05;
    net.layers[1].biases[0] = 0.1;

    check(sne_network_forward(&net, input, 2U) == SNE_OK,
          "two layers: forward succeeds");
    check(sne_almost_equal(net.layers[0].z[0], -0.05, 1e-12),
          "two layers: layer 0 output 0 z");
    check(sne_almost_equal(net.layers[0].z[1], -0.15, 1e-12),
          "two layers: layer 0 output 1 z");
    check(sne_almost_equal(net.layers[0].a[0], sig(-0.05), 1e-12) &&
          sne_almost_equal(net.layers[0].a[1], sig(-0.15), 1e-12),
          "two layers: layer 0 applies sigmoid");

    expected_z1 = 0.5 * sig(-0.05) + 0.6 * sig(-0.15) + 0.1;
    check(sne_almost_equal(net.layers[1].z[0], expected_z1, 1e-12),
          "two layers: layer 1 consumes the previous activation");
    check(sne_almost_equal(net.layers[1].a[0], sig(expected_z1), 1e-12),
          "two layers: layer 1 applies sigmoid");

    sne_network_destroy(&net);
}

static void test_output(void)
{
    const size_t sizes[3] = {2U, 3U, 2U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    const sne_real input[2] = {1.0, 2.0};
    const sne_real *values = NULL;
    size_t count = 0U;
    Network net;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK &&
          sne_network_forward(&net, input, 2U) == SNE_OK,
          "output: network created and run");
    check(sne_network_output(&net, &values, &count) == SNE_OK,
          "output: returns the last layer");
    check(count == 2U, "output: count is the last layer width");
    check(values == net.layers[1].a && values[0] == net.layers[1].a[0],
          "output: the pointer is the last layer a buffer");

    sne_network_destroy(&net);
}

static void test_softmax_output(void)
{
    const size_t sizes[3] = {2U, 3U, 3U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SOFTMAX};
    const sne_real input[2] = {0.5, -0.5};
    Network net;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK &&
          sne_network_forward(&net, input, 2U) == SNE_OK,
          "softmax layer: network created and run");
    check(sne_almost_equal(
              net.layers[1].a[0] + net.layers[1].a[1] + net.layers[1].a[2],
              1.0, 1e-12),
          "softmax layer: the outputs sum to one");
    check(sne_almost_equal(net.layers[1].a[0], 1.0 / 3.0, 1e-12) &&
          sne_almost_equal(net.layers[1].a[1], 1.0 / 3.0, 1e-12) &&
          sne_almost_equal(net.layers[1].a[2], 1.0 / 3.0, 1e-12),
          "softmax layer: zero logits give a uniform distribution");

    sne_network_destroy(&net);
}

static void test_zero_weights(void)
{
    const size_t sizes[2] = {2U, 2U};
    const ActivationType acts[1] = {ACT_RELU};
    const sne_real input[2] = {5.0, -5.0};
    Network net;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK &&
          sne_network_forward(&net, input, 2U) == SNE_OK &&
          net.layers[0].a[0] == 0.0 && net.layers[0].a[1] == 0.0,
          "zero weights: relu maps a zero z to zero");

    net.layers[0].act_type = ACT_SIGMOID;
    check(sne_network_forward(&net, input, 2U) == SNE_OK &&
          sne_almost_equal(net.layers[0].a[0], 0.5, 1e-12) &&
          sne_almost_equal(net.layers[0].a[1], 0.5, 1e-12),
          "zero weights: sigmoid maps a zero z to one half");

    sne_network_destroy(&net);
}

static void test_determinism(void)
{
    const size_t sizes[3] = {2U, 2U, 1U};
    const ActivationType acts[2] = {ACT_SIGMOID, ACT_SIGMOID};
    const sne_real input[2] = {0.25, -0.75};
    sne_real first[2] = {0.0, 0.0};
    Network net;

    (void)sne_network_create(sizes, acts, 2U, &net);
    net.layers[0].weights[0] = 0.11;
    net.layers[0].weights[1] = -0.22;
    net.layers[0].weights[2] = 0.33;
    net.layers[0].weights[3] = 0.44;
    net.layers[1].weights[0] = -0.55;
    net.layers[1].weights[1] = 0.66;

    (void)sne_network_forward(&net, input, 2U);
    first[0] = net.layers[0].a[0];
    first[1] = net.layers[0].a[1];
    (void)sne_network_forward(&net, input, 2U);

    check(first[0] == net.layers[0].a[0] && first[1] == net.layers[0].a[1],
          "determinism: a repeated forward pass gives the same activations");

    sne_network_destroy(&net);
}

static void test_forward_errors(void)
{
    const size_t sizes[2] = {2U, 2U};
    const ActivationType acts[1] = {ACT_RELU};
    const sne_real input[2] = {1.0, 2.0};
    const sne_real bad[2] = {1.0, (sne_real)INFINITY};
    sne_real *saved = NULL;
    Network net;

    (void)sne_network_create(sizes, acts, 1U, &net);

    check(sne_network_forward(NULL, input, 2U) == SNE_ERR_NULL_PTR,
          "forward: rejects a NULL network");
    check(sne_network_forward(&net, NULL, 2U) == SNE_ERR_NULL_PTR,
          "forward: rejects a NULL input");
    check(sne_network_forward(&net, input, 3U) == SNE_ERR_INVALID_ARG,
          "forward: rejects a long input count");
    check(sne_network_forward(&net, input, 1U) == SNE_ERR_INVALID_ARG,
          "forward: rejects a short input count");
    check(sne_network_forward(&net, bad, 2U) == SNE_ERR_INVALID_ARG,
          "forward: rejects a non-finite input");

    saved = net.layers[0].weights;
    net.layers[0].weights = NULL;
    check(sne_network_forward(&net, input, 2U) == SNE_ERR_NULL_PTR,
          "forward: rejects a network with a missing buffer");
    net.layers[0].weights = saved;

    check(sne_network_forward(&net, input, 2U) == SNE_OK,
          "forward: the repaired network runs again");

    sne_network_destroy(&net);
}

static void test_output_errors(void)
{
    const size_t sizes[2] = {2U, 1U};
    const ActivationType acts[1] = {ACT_RELU};
    const sne_real *values = NULL;
    size_t count = 0U;
    Network net;
    Network zeroed;

    zeroed.num_layers = 0U;
    zeroed.layers = NULL;

    (void)sne_network_create(sizes, acts, 1U, &net);

    check(sne_network_output(NULL, &values, &count) == SNE_ERR_NULL_PTR,
          "output: rejects a NULL network");
    check(sne_network_output(&net, NULL, &count) == SNE_ERR_NULL_PTR,
          "output: rejects a NULL out_values");
    check(sne_network_output(&net, &values, NULL) == SNE_ERR_NULL_PTR,
          "output: rejects a NULL out_count");
    check(sne_network_output(&zeroed, &values, &count) == SNE_ERR_INVALID_ARG,
          "output: rejects a zeroed network");

    sne_network_destroy(&net);
}

int main(void)
{
    printf("=== Running Forward Propagation Unit Tests ===\n");
    test_single_layer();
    test_two_layers();
    test_output();
    test_softmax_output();
    test_zero_weights();
    test_determinism();
    test_forward_errors();
    test_output_errors();
    printf("=== All Forward Propagation Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
