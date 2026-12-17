#include "ai/backprop.h"
#include "ai/forward.h"
#include "ai/loss.h"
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

static int close_to(sne_real value, sne_real expected, sne_real tolerance)
{
    return fabs(value - expected) <= tolerance;
}

static void test_single_layer(void)
{
    const size_t sizes[2] = {1U, 1U};
    const ActivationType acts[1] = {ACT_SIGMOID};
    const sne_real input[1] = {1.0};
    const sne_real target[1] = {0.0};
    Network net;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 0U, 0U, 1.0) == SNE_OK &&
          sne_network_forward(&net, input, 1U) == SNE_OK,
          "single: network created and run");
    check(close_to(net.layers[0].a[0], 0.7310585786300049, 1e-12),
          "single: the sigmoid output is 0.7310585786300049");
    check(sne_network_backward(&net, target, 1U, LOSS_MSE) == SNE_OK &&
          close_to(net.layers[0].delta[0], 0.28746968091443026, 1e-12),
          "single: the output delta matches grad times slope");
    check(net.layers[0].delta[0] > 0.0,
          "single: the delta is positive for a target below the output");
    check(net.layers[0].weights[0] == 1.0,
          "single: backward leaves the weights untouched");

    sne_network_destroy(&net);
}

static void test_sgd(void)
{
    const size_t sizes[2] = {1U, 1U};
    const ActivationType acts[1] = {ACT_SIGMOID};
    const sne_real input[1] = {1.0};
    const sne_real target[1] = {0.0};
    Network net;
    Network slow;
    sne_real delta = 0.0;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK &&
          sne_network_create(sizes, acts, 1U, &slow) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 0U, 0U, 1.0) == SNE_OK &&
          sne_network_set_weight(&slow, 0U, 0U, 0U, 1.0) == SNE_OK &&
          sne_network_forward(&net, input, 1U) == SNE_OK &&
          sne_network_forward(&slow, input, 1U) == SNE_OK &&
          sne_network_backward(&net, target, 1U, LOSS_MSE) == SNE_OK &&
          sne_network_backward(&slow, target, 1U, LOSS_MSE) == SNE_OK,
          "sgd: two identical networks are prepared");

    delta = net.layers[0].delta[0];

    check(sne_network_sgd_step(&net, input, 1U, 0.5) == SNE_OK,
          "sgd: the step succeeds");
    check(close_to(net.layers[0].weights[0], 0.8562651595427848, 1e-12),
          "sgd: the weight matches w - lr * delta * input");
    check(close_to(net.layers[0].biases[0], -0.14373484045721513, 1e-12),
          "sgd: the bias matches b - lr * delta");
    check(net.layers[0].weights[0] < 1.0,
          "sgd: the weight moves against the gradient");
    check(net.layers[0].delta[0] == delta,
          "sgd: the delta is unchanged by the update");

    check(sne_network_sgd_step(&slow, input, 1U, 0.1) == SNE_OK &&
          fabs(slow.layers[0].weights[0] - 1.0) < fabs(net.layers[0].weights[0] - 1.0),
          "sgd: a larger learning rate moves further");

    sne_network_destroy(&net);
    sne_network_destroy(&slow);
}

static void test_two_layers(void)
{
    const size_t sizes[3] = {2U, 2U, 1U};
    const ActivationType acts[2] = {ACT_SIGMOID, ACT_SIGMOID};
    const sne_real input[2] = {1.0, -1.0};
    const sne_real target[1] = {1.0};
    Network net;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 0U, 0U, 0.5) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 0U, 1U, -0.25) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 1U, 0U, 0.75) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 1U, 1U, 0.5) == SNE_OK &&
          sne_network_set_weight(&net, 1U, 0U, 0U, 1.0) == SNE_OK &&
          sne_network_set_weight(&net, 1U, 0U, 1U, -0.5) == SNE_OK,
          "two: the weights are stored");

    net.layers[0].biases[0] = 0.1;
    net.layers[0].biases[1] = -0.2;
    net.layers[1].biases[0] = 0.05;

    check(sne_network_forward(&net, input, 2U) == SNE_OK,
          "two: the forward pass runs");
    check(close_to(net.layers[0].a[0], 0.7005671424739729, 1e-12) &&
          close_to(net.layers[0].a[1], 0.5124973964842103, 1e-12),
          "two: the hidden activations match");
    check(close_to(net.layers[1].a[0], 0.6211232184862717, 1e-12),
          "two: the output activation matches");

    check(sne_network_backward(&net, target, 1U, LOSS_MSE) == SNE_OK,
          "two: the backward pass runs");
    check(close_to(net.layers[1].delta[0], -0.17832151397798707, 1e-12),
          "two: the output delta matches grad times slope");
    check(close_to(net.layers[0].delta[0], -0.03740700709631783, 1e-12),
          "two: the hidden delta 0 matches slope times weight times delta");
    check(close_to(net.layers[0].delta[1], 0.02227626368165046, 1e-12),
          "two: the hidden delta 1 matches slope times weight times delta");
    check(net.layers[0].delta[0] != 0.0 && net.layers[0].delta[1] != 0.0,
          "two: both hidden deltas are non-zero");

    sne_network_destroy(&net);
}

static void test_relu(void)
{
    const size_t sizes[3] = {1U, 2U, 1U};
    const ActivationType acts[2] = {ACT_RELU, ACT_SIGMOID};
    const sne_real input[1] = {1.0};
    const sne_real target[1] = {1.0};
    Network net;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 0U, 0U, -1.0) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 1U, 0U, 1.0) == SNE_OK &&
          sne_network_set_weight(&net, 1U, 0U, 0U, 1.0) == SNE_OK &&
          sne_network_set_weight(&net, 1U, 0U, 1U, 1.0) == SNE_OK &&
          sne_network_forward(&net, input, 1U) == SNE_OK,
          "relu: a 1 -> 2 -> 1 network is prepared");
    check(net.layers[0].z[0] < 0.0 && net.layers[0].z[1] > 0.0,
          "relu: the hidden logits straddle zero");
    check(sne_network_backward(&net, target, 1U, LOSS_MSE) == SNE_OK &&
          net.layers[0].delta[0] == 0.0,
          "relu: a negative hidden z gives a zero delta");
    check(net.layers[0].delta[1] != 0.0,
          "relu: a positive hidden z gives a non-zero delta");

    sne_network_destroy(&net);
}

static void test_softmax(void)
{
    const size_t sizes[2] = {2U, 2U};
    const ActivationType acts[1] = {ACT_SOFTMAX};
    const sne_real input[2] = {1.0, 0.0};
    const sne_real target[2] = {1.0, 0.0};
    Network net;
    sne_real sum = 0.0;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 0U, 0U, 1.0) == SNE_OK &&
          sne_network_set_weight(&net, 0U, 1U, 1U, 1.0) == SNE_OK &&
          sne_network_forward(&net, input, 2U) == SNE_OK,
          "softmax: an identity network is prepared");
    check(close_to(net.layers[0].a[0], 0.7310585786300049, 1e-12) &&
          close_to(net.layers[0].a[1], 0.2689414213699951, 1e-12),
          "softmax: the outputs sum to one");
    check(sne_network_backward(&net, target, 2U, LOSS_CROSS_ENTROPY) == SNE_OK &&
          close_to(net.layers[0].delta[0], -0.13447071068499755, 1e-12) &&
          close_to(net.layers[0].delta[1], 0.13447071068499755, 1e-12),
          "softmax: the delta is (a - y) / n");

    sum = net.layers[0].delta[0] + net.layers[0].delta[1];

    check(close_to(sum, 0.0, 1e-15), "softmax: the deltas sum to zero");
    check(sne_network_backward(&net, target, 2U, LOSS_MSE) == SNE_ERR_INVALID_ARG,
          "softmax: cross entropy is required, mse is rejected");

    sne_network_destroy(&net);
}

static void test_hidden_softmax(void)
{
    const size_t sizes[3] = {2U, 2U, 1U};
    const ActivationType acts[2] = {ACT_SOFTMAX, ACT_SIGMOID};
    const sne_real input[2] = {1.0, 0.0};
    const sne_real target[1] = {1.0};
    Network net;

    check(sne_network_create(sizes, acts, 2U, &net) == SNE_OK &&
          sne_network_forward(&net, input, 2U) == SNE_OK,
          "softmax: a hidden softmax network runs forward");
    check(sne_network_backward(&net, target, 1U, LOSS_MSE) == SNE_ERR_INVALID_ARG,
          "softmax: a hidden softmax layer is rejected");

    sne_network_destroy(&net);
}

static void test_train(void)
{
    const size_t sizes[2] = {1U, 1U};
    const ActivationType acts[1] = {ACT_SIGMOID};
    const sne_real input[1] = {1.0};
    const sne_real target[1] = {1.0};
    Network net;
    Network mirror;
    const sne_real *values = NULL;
    size_t count = 0U;
    sne_real loss = -1.0;
    sne_real previous = 0.0;
    sne_real mirror_loss = 0.0;
    int decreasing = 1;
    int step = 0;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK &&
          sne_network_create(sizes, acts, 1U, &mirror) == SNE_OK,
          "train: two networks created");

    check(sne_network_train_step(&net, input, 1U, target, 1U, LOSS_MSE, 0.5, &loss) == SNE_OK &&
          close_to(loss, 0.25, 1e-15),
          "train: the first loss is one quarter");

    check(sne_network_forward(&mirror, input, 1U) == SNE_OK &&
          sne_network_output(&mirror, &values, &count) == SNE_OK &&
          sne_loss_value(LOSS_MSE, values, target, count, &mirror_loss) == SNE_OK &&
          close_to(loss, mirror_loss, 1e-15),
          "train: the reported loss is the pre-update loss");

    previous = loss;

    for (step = 0; step < 199; ++step) {
        if (sne_network_train_step(&net, input, 1U, target, 1U, LOSS_MSE, 0.5, &loss) != SNE_OK) {
            decreasing = 0;
            break;
        }
        if (!(loss < previous)) {
            decreasing = 0;
        }
        previous = loss;
    }

    check(decreasing, "train: the loss decreases every step");
    check(loss < 0.01, "train: the loss after 200 steps is small");
    check(net.layers[0].weights[0] != 0.0 || net.layers[0].biases[0] != 0.0,
          "train: the parameters moved");

    sne_network_destroy(&net);
    sne_network_destroy(&mirror);
}

static void test_rejects(void)
{
    const size_t sizes[2] = {1U, 1U};
    const ActivationType acts[1] = {ACT_SIGMOID};
    const sne_real input[1] = {1.0};
    const sne_real target[1] = {1.0};
    const sne_real bad[1] = {NAN};
    Network net;
    Network zeroed;
    sne_real loss = 0.0;

    zeroed.num_layers = 0U;
    zeroed.layers = NULL;

    check(sne_network_create(sizes, acts, 1U, &net) == SNE_OK &&
          sne_network_forward(&net, input, 1U) == SNE_OK,
          "rejects: a network is prepared");

    check(sne_network_backward(NULL, target, 1U, LOSS_MSE) == SNE_ERR_NULL_PTR,
          "backward: rejects a NULL network");
    check(sne_network_backward(&net, NULL, 1U, LOSS_MSE) == SNE_ERR_NULL_PTR,
          "backward: rejects a NULL target");
    check(sne_network_backward(&net, target, 0U, LOSS_MSE) == SNE_ERR_INVALID_ARG,
          "backward: rejects a short target");
    check(sne_network_backward(&net, target, 2U, LOSS_MSE) == SNE_ERR_INVALID_ARG,
          "backward: rejects a long target");
    check(sne_network_backward(&net, target, 1U, (LossType)3) == SNE_ERR_INVALID_ARG,
          "backward: rejects an unknown loss");
    check(sne_network_backward(&zeroed, target, 1U, LOSS_MSE) != SNE_OK,
          "backward: rejects a zeroed network");
    check(sne_network_backward(&net, bad, 1U, LOSS_MSE) == SNE_ERR_INVALID_ARG,
          "backward: rejects a non-finite target");

    check(sne_network_sgd_step(NULL, input, 1U, 0.5) == SNE_ERR_NULL_PTR,
          "sgd: rejects a NULL network");
    check(sne_network_sgd_step(&net, NULL, 1U, 0.5) == SNE_ERR_NULL_PTR,
          "sgd: rejects a NULL input");
    check(sne_network_sgd_step(&net, input, 2U, 0.5) == SNE_ERR_INVALID_ARG,
          "sgd: rejects a long input");
    check(sne_network_sgd_step(&net, input, 0U, 0.5) == SNE_ERR_INVALID_ARG,
          "sgd: rejects a short input");
    check(sne_network_sgd_step(&net, input, 1U, 0.0) == SNE_ERR_INVALID_ARG,
          "sgd: rejects a zero learning rate");
    check(sne_network_sgd_step(&net, input, 1U, -0.5) == SNE_ERR_INVALID_ARG,
          "sgd: rejects a negative learning rate");
    check(sne_network_sgd_step(&net, input, 1U, NAN) == SNE_ERR_INVALID_ARG,
          "sgd: rejects a non-finite learning rate");
    check(sne_network_sgd_step(&net, bad, 1U, 0.5) == SNE_ERR_INVALID_ARG,
          "sgd: rejects a non-finite input");

    check(sne_network_train_step(&net, input, 1U, target, 1U, LOSS_MSE, 0.5, NULL) == SNE_ERR_NULL_PTR,
          "train: rejects a NULL out_loss");
    check(sne_network_train_step(&net, input, 1U, target, 1U, LOSS_MSE, 0.0, &loss) == SNE_ERR_INVALID_ARG,
          "train: rejects a zero learning rate");

    sne_network_destroy(&net);
}

int main(void)
{
    printf("=== Running Backpropagation Unit Tests ===\n");
    test_single_layer();
    test_sgd();
    test_two_layers();
    test_relu();
    test_softmax();
    test_hidden_softmax();
    test_train();
    test_rejects();
    printf("=== All Backpropagation Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
