#include <math.h>
#include <stddef.h>
#include "ai/activation.h"
#include "core/math_ops.h"

int sne_activation_is_valid(ActivationType act_type)
{
    return act_type == ACT_RELU || act_type == ACT_SIGMOID ||
           act_type == ACT_SOFTMAX;
}

static sne_real relu_of(sne_real z)
{
    return (z > 0.0) ? z : 0.0;
}

static sne_real sigmoid_of(sne_real z)
{
    sne_real e = 0.0;

    if (z >= 0.0) {
        return 1.0 / (1.0 + exp(-z));
    }

    e = exp(z);
    return e / (1.0 + e);
}

static SneStatus softmax_vector(const sne_real *z, sne_real *out_a, size_t count)
{
    sne_real max_z = 0.0;
    sne_real sum = 0.0;
    size_t i = 0U;

    max_z = z[0];

    for (i = 1U; i < count; ++i) {
        if (z[i] > max_z) {
            max_z = z[i];
        }
    }

    for (i = 0U; i < count; ++i) {
        out_a[i] = exp(z[i] - max_z);
        sum += out_a[i];
    }

    if (!sne_is_finite(sum) || sum <= 0.0) {
        return SNE_ERR_OVERFLOW;
    }

    for (i = 0U; i < count; ++i) {
        out_a[i] = out_a[i] / sum;
    }

    return SNE_OK;
}

SneStatus sne_activation_apply(
    ActivationType act_type,
    sne_real z,
    sne_real *out_a)
{
    if (out_a == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (!sne_is_finite(z)) {
        return SNE_ERR_INVALID_ARG;
    }

    switch (act_type) {
    case ACT_RELU:
        *out_a = relu_of(z);
        return SNE_OK;
    case ACT_SIGMOID:
        *out_a = sigmoid_of(z);
        return SNE_OK;
    case ACT_SOFTMAX:
        return SNE_ERR_INVALID_ARG;
    default:
        return SNE_ERR_INVALID_ARG;
    }
}

SneStatus sne_activation_apply_vector(
    ActivationType act_type,
    const sne_real *z,
    sne_real *out_a,
    size_t count)
{
    size_t i = 0U;

    if (z == NULL || out_a == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (count == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (!sne_activation_is_valid(act_type)) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i < count; ++i) {
        if (!sne_is_finite(z[i])) {
            return SNE_ERR_INVALID_ARG;
        }
    }

    if (act_type == ACT_SOFTMAX) {
        if (z == out_a) {
            return SNE_ERR_INVALID_ARG;
        }
        return softmax_vector(z, out_a, count);
    }

    for (i = 0U; i < count; ++i) {
        if (act_type == ACT_RELU) {
            out_a[i] = relu_of(z[i]);
        } else {
            out_a[i] = sigmoid_of(z[i]);
        }
    }

    return SNE_OK;
}

SneStatus sne_activation_derivative(
    ActivationType act_type,
    sne_real z,
    sne_real a,
    sne_real *out_value)
{
    if (out_value == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (!sne_is_finite(z) || !sne_is_finite(a)) {
        return SNE_ERR_INVALID_ARG;
    }

    switch (act_type) {
    case ACT_RELU:
        *out_value = (z > 0.0) ? 1.0 : 0.0;
        return SNE_OK;
    case ACT_SIGMOID:
        *out_value = a * (1.0 - a);
        return SNE_OK;
    case ACT_SOFTMAX:
        return SNE_ERR_INVALID_ARG;
    default:
        return SNE_ERR_INVALID_ARG;
    }
}
