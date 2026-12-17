#include "ai/loss.h"

#include <math.h>

#include "core/math_ops.h"

static int loss_vector_is_finite(const sne_real *values, size_t count)
{
    size_t i = 0U;

    for (i = 0U; i < count; ++i) {
        if (!sne_is_finite(values[i])) {
            return 0;
        }
    }

    return 1;
}

static int loss_vector_is_probability(const sne_real *values, size_t count)
{
    size_t i = 0U;

    for (i = 0U; i < count; ++i) {
        if (values[i] < 0.0 || values[i] > 1.0) {
            return 0;
        }
    }

    return 1;
}

static sne_real loss_clamp_probability(sne_real value)
{
    if (value < SNE_LOSS_EPS) {
        return SNE_LOSS_EPS;
    }

    if (value > 1.0 - SNE_LOSS_EPS) {
        return 1.0 - SNE_LOSS_EPS;
    }

    return value;
}

SneStatus sne_loss_type_is_valid(LossType loss_type)
{
    if (loss_type == LOSS_MSE || loss_type == LOSS_CROSS_ENTROPY) {
        return SNE_OK;
    }

    return SNE_ERR_INVALID_ARG;
}

SneStatus sne_loss_value(
    LossType loss_type,
    const sne_real *predicted,
    const sne_real *target,
    size_t count,
    sne_real *out_loss)
{
    sne_real sum = 0.0;
    size_t i = 0U;

    if (predicted == NULL || target == NULL || out_loss == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sne_loss_type_is_valid(loss_type) != SNE_OK) {
        return SNE_ERR_INVALID_ARG;
    }

    if (count == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (!loss_vector_is_finite(predicted, count) ||
        !loss_vector_is_finite(target, count)) {
        return SNE_ERR_INVALID_ARG;
    }

    if (loss_type == LOSS_CROSS_ENTROPY &&
        !loss_vector_is_probability(predicted, count)) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    for (i = 0U; i < count; ++i) {
        if (loss_type == LOSS_MSE) {
            sne_real diff = predicted[i] - target[i];

            sum += diff * diff;
        } else {
            sne_real a = loss_clamp_probability(predicted[i]);

            sum -= target[i] * log(a) + (1.0 - target[i]) * log(1.0 - a);
        }
    }

    sum /= (sne_real)count;

    if (!sne_is_finite(sum)) {
        return SNE_ERR_INVALID_ARG;
    }

    *out_loss = sum;
    return SNE_OK;
}

SneStatus sne_loss_element_gradient(
    LossType loss_type,
    sne_real predicted,
    sne_real target,
    size_t count,
    sne_real *out_grad)
{
    sne_real grad = 0.0;

    if (out_grad == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sne_loss_type_is_valid(loss_type) != SNE_OK) {
        return SNE_ERR_INVALID_ARG;
    }

    if (count == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (!sne_is_finite(predicted) || !sne_is_finite(target)) {
        return SNE_ERR_INVALID_ARG;
    }

    if (loss_type == LOSS_MSE) {
        grad = 2.0 * (predicted - target) / (sne_real)count;
    } else {
        sne_real a = 0.0;

        if (predicted < 0.0 || predicted > 1.0) {
            return SNE_ERR_OUT_OF_RANGE;
        }

        a = loss_clamp_probability(predicted);
        grad = (a - target) / ((sne_real)count * a * (1.0 - a));
    }

    if (!sne_is_finite(grad)) {
        return SNE_ERR_INVALID_ARG;
    }

    *out_grad = grad;
    return SNE_OK;
}

SneStatus sne_loss_gradient(
    LossType loss_type,
    const sne_real *predicted,
    const sne_real *target,
    size_t count,
    sne_real *out_grad)
{
    size_t i = 0U;

    if (predicted == NULL || target == NULL || out_grad == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sne_loss_type_is_valid(loss_type) != SNE_OK) {
        return SNE_ERR_INVALID_ARG;
    }

    if (count == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (!loss_vector_is_finite(predicted, count) ||
        !loss_vector_is_finite(target, count)) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i < count; ++i) {
        SneStatus status = sne_loss_element_gradient(
            loss_type, predicted[i], target[i], count, &out_grad[i]);

        if (status != SNE_OK) {
            return status;
        }
    }

    return SNE_OK;
}
