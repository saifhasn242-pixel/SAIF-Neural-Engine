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

static void test_type(void)
{
    check(sne_loss_type_is_valid(LOSS_MSE) == SNE_OK,
          "type: mean squared error is known");
    check(sne_loss_type_is_valid(LOSS_CROSS_ENTROPY) == SNE_OK,
          "type: cross entropy is known");
    check(sne_loss_type_is_valid((LossType)4) == SNE_ERR_INVALID_ARG,
          "type: rejects an unknown loss");
}

static void test_mse_value(void)
{
    const sne_real perfect[2] = {0.5, 0.5};
    const sne_real perfect_target[2] = {0.5, 0.5};
    const sne_real flipped[2] = {1.0, 0.0};
    const sne_real flipped_target[2] = {0.0, 1.0};
    const sne_real small[2] = {0.2, 0.4};
    const sne_real zero_target[2] = {0.0, 0.0};
    const sne_real single[1] = {0.3};
    const sne_real single_target[1] = {0.0};
    sne_real loss = -1.0;

    check(sne_loss_value(LOSS_MSE, perfect, perfect_target, 2U, &loss) == SNE_OK &&
          close_to(loss, 0.0, 1e-15),
          "mse: a perfect prediction costs nothing");
    check(sne_loss_value(LOSS_MSE, flipped, flipped_target, 2U, &loss) == SNE_OK &&
          close_to(loss, 1.0, 1e-15),
          "mse: two flipped predictions cost one");
    check(sne_loss_value(LOSS_MSE, small, zero_target, 2U, &loss) == SNE_OK &&
          close_to(loss, 0.1, 1e-15),
          "mse: the loss is the mean over the vector");
    check(sne_loss_value(LOSS_MSE, single, single_target, 1U, &loss) == SNE_OK &&
          close_to(loss, 0.09, 1e-15),
          "mse: a single element is squared");
}

static void test_mse_gradient(void)
{
    const sne_real perfect[2] = {0.5, 0.5};
    const sne_real perfect_target[2] = {0.5, 0.5};
    const sne_real flipped[2] = {1.0, 0.0};
    const sne_real flipped_target[2] = {0.0, 1.0};
    const sne_real above[2] = {0.8, 0.2};
    const sne_real above_target[2] = {0.5, 0.5};
    sne_real grad[2] = {0.0, 0.0};
    sne_real element = 0.0;

    check(sne_loss_gradient(LOSS_MSE, perfect, perfect_target, 2U, grad) == SNE_OK &&
          close_to(grad[0], 0.0, 1e-15) && close_to(grad[1], 0.0, 1e-15),
          "mse gradient: a perfect prediction has no gradient");
    check(sne_loss_gradient(LOSS_MSE, flipped, flipped_target, 2U, grad) == SNE_OK &&
          close_to(grad[0], 1.0, 1e-15) && close_to(grad[1], -1.0, 1e-15),
          "mse gradient: two flipped predictions give plus and minus one");
    check(sne_loss_gradient(LOSS_MSE, above, above_target, 2U, grad) == SNE_OK &&
          grad[0] > 0.0 && grad[1] < 0.0,
          "mse gradient: the sign follows the error");
    check(sne_loss_element_gradient(LOSS_MSE, 0.8, 0.5, 2U, &element) == SNE_OK &&
          close_to(element, grad[0], 1e-15),
          "mse gradient: the element form matches the vector form");
}

static void test_ce_value(void)
{
    const sne_real perfect[2] = {1.0, 0.0};
    const sne_real perfect_target[2] = {1.0, 0.0};
    const sne_real coin[2] = {0.5, 0.5};
    const sne_real coin_target[2] = {1.0, 0.0};
    const sne_real confident[1] = {0.9};
    const sne_real one[1] = {1.0};
    const sne_real saturated[1] = {1.0};
    const sne_real zeroed[1] = {0.0};
    sne_real loss = -1.0;

    check(sne_loss_value(LOSS_CROSS_ENTROPY, perfect, perfect_target, 2U, &loss) == SNE_OK &&
          close_to(loss, 0.0, 1e-11),
          "ce: a perfect prediction costs nothing");
    check(sne_loss_value(LOSS_CROSS_ENTROPY, coin, coin_target, 2U, &loss) == SNE_OK &&
          close_to(loss, log(2.0), 1e-12),
          "ce: a coin flip on two classes costs ln 2");
    check(sne_loss_value(LOSS_CROSS_ENTROPY, confident, one, 1U, &loss) == SNE_OK &&
          close_to(loss, -log(0.9), 1e-12),
          "ce: a confident correct prediction costs minus ln 0.9");
    check(sne_loss_value(LOSS_CROSS_ENTROPY, saturated, one, 1U, &loss) == SNE_OK &&
          isfinite(loss) && loss >= 0.0 && loss < 1e-9,
          "ce: a saturated prediction stays finite");
    check(sne_loss_value(LOSS_CROSS_ENTROPY, zeroed, zeroed, 1U, &loss) == SNE_OK &&
          isfinite(loss) && loss >= 0.0 && loss < 1e-9,
          "ce: a zero prediction stays finite");
}

static void test_ce_gradient(void)
{
    const sne_real half[1] = {0.5};
    const sne_real one[1] = {1.0};
    const sne_real zero[1] = {0.0};
    const sne_real confident[1] = {0.9};
    const sne_real saturated[1] = {1.0};
    const sne_real vector[2] = {0.5, 0.5};
    const sne_real vector_target[2] = {1.0, 0.0};
    sne_real grad[2] = {0.0, 0.0};
    sne_real element = 0.0;

    check(sne_loss_gradient(LOSS_CROSS_ENTROPY, half, one, 1U, grad) == SNE_OK &&
          close_to(grad[0], -2.0, 1e-12),
          "ce gradient: one half against a target of one is minus two");
    check(sne_loss_gradient(LOSS_CROSS_ENTROPY, confident, one, 1U, grad) == SNE_OK &&
          close_to(grad[0], -1.1111111111111107, 1e-12),
          "ce gradient: 0.9 against a target of one is minus ten ninths");
    check(sne_loss_gradient(LOSS_CROSS_ENTROPY, half, one, 1U, grad) == SNE_OK &&
          grad[0] < 0.0,
          "ce gradient: a target above the prediction pulls up");
    check(sne_loss_gradient(LOSS_CROSS_ENTROPY, half, zero, 1U, grad) == SNE_OK &&
          grad[0] > 0.0,
          "ce gradient: a target below the prediction pulls down");
    check(sne_loss_gradient(LOSS_CROSS_ENTROPY, saturated, one, 1U, grad) == SNE_OK &&
          isfinite(grad[0]) && close_to(grad[0], -1.0, 1e-6),
          "ce gradient: a saturated prediction keeps a finite gradient");
    check(sne_loss_gradient(LOSS_CROSS_ENTROPY, vector, vector_target, 2U, grad) == SNE_OK &&
          sne_loss_element_gradient(LOSS_CROSS_ENTROPY, 0.5, 1.0, 2U, &element) == SNE_OK &&
          close_to(element, grad[0], 1e-15),
          "ce gradient: the element form matches the vector form");
}

static void test_rejects(void)
{
    const sne_real values[2] = {0.5, 0.5};
    const sne_real targets[2] = {1.0, 0.0};
    const sne_real above_one[1] = {1.5};
    const sne_real negative[1] = {-0.1};
    const sne_real bad[1] = {NAN};
    sne_real loss = 0.0;
    sne_real grad[2] = {0.0, 0.0};
    sne_real element = 0.0;

    check(sne_loss_value(LOSS_MSE, NULL, targets, 2U, &loss) == SNE_ERR_NULL_PTR,
          "loss: rejects a NULL prediction");
    check(sne_loss_value(LOSS_MSE, values, NULL, 2U, &loss) == SNE_ERR_NULL_PTR,
          "loss: rejects a NULL target");
    check(sne_loss_value(LOSS_MSE, values, targets, 2U, NULL) == SNE_ERR_NULL_PTR,
          "loss: rejects a NULL out_loss");
    check(sne_loss_value(LOSS_MSE, values, targets, 0U, &loss) == SNE_ERR_INVALID_ARG,
          "loss: rejects a zero count");
    check(sne_loss_value((LossType)6, values, targets, 2U, &loss) == SNE_ERR_INVALID_ARG,
          "loss: rejects an unknown loss");
    check(sne_loss_value(LOSS_MSE, bad, targets, 1U, &loss) == SNE_ERR_INVALID_ARG,
          "loss: rejects a non-finite prediction");
    check(sne_loss_value(LOSS_MSE, values, bad, 1U, &loss) == SNE_ERR_INVALID_ARG,
          "loss: rejects a non-finite target");
    check(sne_loss_value(LOSS_CROSS_ENTROPY, above_one, targets, 1U, &loss) == SNE_ERR_OUT_OF_RANGE,
          "ce: rejects a prediction above one");
    check(sne_loss_value(LOSS_CROSS_ENTROPY, negative, targets, 1U, &loss) == SNE_ERR_OUT_OF_RANGE,
          "ce: rejects a negative prediction");
    check(sne_loss_gradient(LOSS_MSE, values, targets, 2U, NULL) == SNE_ERR_NULL_PTR,
          "gradient: rejects a NULL out_grad");
    check(sne_loss_gradient(LOSS_MSE, values, targets, 0U, grad) == SNE_ERR_INVALID_ARG,
          "gradient: rejects a zero count");
    check(sne_loss_gradient((LossType)8, values, targets, 2U, grad) == SNE_ERR_INVALID_ARG,
          "gradient: rejects an unknown loss");
    check(sne_loss_gradient(LOSS_MSE, NULL, targets, 2U, grad) == SNE_ERR_NULL_PTR,
          "gradient: rejects a NULL prediction");
    check(sne_loss_element_gradient(LOSS_MSE, 0.5, 0.5, 2U, NULL) == SNE_ERR_NULL_PTR,
          "element: rejects a NULL out_grad");
    check(sne_loss_element_gradient(LOSS_CROSS_ENTROPY, 1.5, 1.0, 1U, &element) == SNE_ERR_OUT_OF_RANGE,
          "element: rejects an out-of-range prediction for cross entropy");
    check(sne_loss_element_gradient(LOSS_MSE, 0.5, 0.5, 0U, &element) == SNE_ERR_INVALID_ARG,
          "element: rejects a zero count");
}

int main(void)
{
    printf("=== Running Loss Function Unit Tests ===\n");
    test_type();
    test_mse_value();
    test_mse_gradient();
    test_ce_value();
    test_ce_gradient();
    test_rejects();
    printf("=== All Loss Function Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
