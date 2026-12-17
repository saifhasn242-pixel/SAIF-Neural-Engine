#include "ai/activation.h"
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

static void test_relu(void)
{
    sne_real out = -1.0;

    check(sne_activation_apply(ACT_RELU, 2.5, &out) == SNE_OK && out == 2.5,
          "relu: a positive input passes through");
    check(sne_activation_apply(ACT_RELU, -3.0, &out) == SNE_OK && out == 0.0,
          "relu: a negative input becomes zero");
    check(sne_activation_apply(ACT_RELU, 0.0, &out) == SNE_OK && out == 0.0,
          "relu: zero stays zero");
}

static void test_sigmoid(void)
{
    sne_real out = -1.0;
    sne_real pos = 0.0;
    sne_real neg = 0.0;

    check(sne_activation_apply(ACT_SIGMOID, 0.0, &out) == SNE_OK &&
          sne_almost_equal(out, 0.5, 1e-12),
          "sigmoid: zero maps to one half");
    check(sne_activation_apply(ACT_SIGMOID, 40.0, &out) == SNE_OK &&
          out > 0.999 && out <= 1.0,
          "sigmoid: a large positive input saturates near one");
    check(sne_activation_apply(ACT_SIGMOID, -40.0, &out) == SNE_OK &&
          out >= 0.0 && out < 1e-3,
          "sigmoid: a large negative input saturates near zero");

    (void)sne_activation_apply(ACT_SIGMOID, 1.7, &pos);
    (void)sne_activation_apply(ACT_SIGMOID, -1.7, &neg);
    check(sne_almost_equal(pos + neg, 1.0, 1e-12),
          "sigmoid: sigmoid(-z) equals one minus sigmoid(z)");

    check(sne_activation_apply(ACT_SIGMOID, -800.0, &out) == SNE_OK && out == 0.0,
          "sigmoid: an extreme negative input does not overflow");
}

static void test_softmax(void)
{
    const sne_real z[3] = {1.0, 2.0, 3.0};
    const sne_real flat[3] = {5.0, 5.0, 5.0};
    const sne_real big[3] = {1000.0, 1001.0, 1002.0};
    const sne_real single[1] = {-4.0};
    sne_real a[3] = {0.0, 0.0, 0.0};

    check(sne_activation_apply_vector(ACT_SOFTMAX, z, a, 3U) == SNE_OK,
          "softmax: applies to a three element vector");
    check(sne_almost_equal(a[0] + a[1] + a[2], 1.0, 1e-12),
          "softmax: the outputs sum to one");
    check(a[0] < a[1] && a[1] < a[2],
          "softmax: the ordering of the inputs is preserved");

    check(sne_activation_apply_vector(ACT_SOFTMAX, flat, a, 3U) == SNE_OK &&
          sne_almost_equal(a[0], 1.0 / 3.0, 1e-12) &&
          sne_almost_equal(a[1], 1.0 / 3.0, 1e-12) &&
          sne_almost_equal(a[2], 1.0 / 3.0, 1e-12),
          "softmax: equal inputs give equal outputs");

    check(sne_activation_apply_vector(ACT_SOFTMAX, big, a, 3U) == SNE_OK &&
          sne_is_finite(a[0]) && sne_is_finite(a[1]) && sne_is_finite(a[2]) &&
          sne_almost_equal(a[0] + a[1] + a[2], 1.0, 1e-12),
          "softmax: a large shift stays finite");

    check(sne_activation_apply_vector(ACT_SOFTMAX, single, a, 1U) == SNE_OK &&
          sne_almost_equal(a[0], 1.0, 1e-12),
          "softmax: a single element becomes one");
}

static void test_vector(void)
{
    const sne_real z[4] = {-2.0, -0.5, 0.0, 3.0};
    sne_real a[4] = {0.0, 0.0, 0.0, 0.0};
    sne_real inplace[3] = {-1.0, 2.0, -3.0};

    check(sne_activation_apply_vector(ACT_RELU, z, a, 4U) == SNE_OK &&
          a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0 && a[3] == 3.0,
          "vector: relu maps every element");

    check(sne_activation_apply_vector(ACT_SIGMOID, z, a, 4U) == SNE_OK &&
          a[0] < a[1] && a[1] < a[2] && a[2] < a[3] &&
          sne_almost_equal(a[2], 0.5, 1e-12),
          "vector: sigmoid maps every element");

    check(sne_activation_apply_vector(ACT_RELU, inplace, inplace, 3U) == SNE_OK &&
          inplace[0] == 0.0 && inplace[1] == 2.0 && inplace[2] == 0.0,
          "vector: relu works in place");
}

static void test_errors(void)
{
    const sne_real z[3] = {1.0, 2.0, 3.0};
    const sne_real bad[3] = {1.0, (sne_real)INFINITY, 2.0};
    sne_real a[3] = {0.0, 0.0, 0.0};
    sne_real alias[3] = {1.0, 2.0, 3.0};
    sne_real out = 0.0;

    check(sne_activation_apply(ACT_RELU, 1.0, NULL) == SNE_ERR_NULL_PTR,
          "apply: rejects a NULL out_a");
    check(sne_activation_apply((ActivationType)77, 1.0, &out) == SNE_ERR_INVALID_ARG,
          "apply: rejects an unknown activation");
    check(sne_activation_apply(ACT_SOFTMAX, 1.0, &out) == SNE_ERR_INVALID_ARG,
          "apply: rejects softmax on a single value");
    check(sne_activation_apply(ACT_RELU, (sne_real)NAN, &out) == SNE_ERR_INVALID_ARG,
          "apply: rejects a non-finite input");

    check(sne_activation_apply_vector(ACT_RELU, NULL, a, 3U) == SNE_ERR_NULL_PTR,
          "vector: rejects a NULL z");
    check(sne_activation_apply_vector(ACT_RELU, z, NULL, 3U) == SNE_ERR_NULL_PTR,
          "vector: rejects a NULL out_a");
    check(sne_activation_apply_vector(ACT_RELU, z, a, 0U) == SNE_ERR_INVALID_ARG,
          "vector: rejects a zero count");
    check(sne_activation_apply_vector((ActivationType)77, z, a, 3U) == SNE_ERR_INVALID_ARG,
          "vector: rejects an unknown activation");
    check(sne_activation_apply_vector(ACT_RELU, bad, a, 3U) == SNE_ERR_INVALID_ARG,
          "vector: rejects a non-finite element");
    check(sne_activation_apply_vector(ACT_SOFTMAX, alias, alias, 3U) == SNE_ERR_INVALID_ARG,
          "vector: softmax rejects an aliased output");
}

static void test_derivative(void)
{
    sne_real out = -1.0;

    check(sne_activation_derivative(ACT_RELU, 2.0, 2.0, &out) == SNE_OK && out == 1.0,
          "derivative: relu is one for a positive input");
    check(sne_activation_derivative(ACT_RELU, -2.0, 0.0, &out) == SNE_OK && out == 0.0,
          "derivative: relu is zero for a negative input");
    check(sne_activation_derivative(ACT_RELU, 0.0, 0.0, &out) == SNE_OK && out == 0.0,
          "derivative: relu is zero at the origin");
    check(sne_activation_derivative(ACT_SIGMOID, 0.0, 0.5, &out) == SNE_OK &&
          sne_almost_equal(out, 0.25, 1e-12),
          "derivative: sigmoid at one half is one quarter");
    check(sne_activation_derivative(ACT_SOFTMAX, 1.0, 0.5, &out) == SNE_ERR_INVALID_ARG,
          "derivative: softmax has no scalar derivative");
    check(sne_activation_derivative(ACT_RELU, 1.0, 1.0, NULL) == SNE_ERR_NULL_PTR,
          "derivative: rejects a NULL out_value");
    check(sne_activation_derivative((ActivationType)77, 1.0, 1.0, &out) == SNE_ERR_INVALID_ARG,
          "derivative: rejects an unknown activation");
}

static void test_is_valid(void)
{
    check(sne_activation_is_valid(ACT_RELU) &&
          sne_activation_is_valid(ACT_SIGMOID) &&
          sne_activation_is_valid(ACT_SOFTMAX),
          "is_valid: accepts the three known activations");
    check(!sne_activation_is_valid((ActivationType)77) &&
          !sne_activation_is_valid((ActivationType)(-1)),
          "is_valid: rejects anything else");
}

int main(void)
{
    printf("=== Running Activation Unit Tests ===\n");
    test_relu();
    test_sigmoid();
    test_softmax();
    test_vector();
    test_errors();
    test_derivative();
    test_is_valid();
    printf("=== All Activation Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
