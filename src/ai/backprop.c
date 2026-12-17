#include "ai/backprop.h"

#include <stddef.h>

#include "ai/activation.h"
#include "ai/forward.h"
#include "ai/loss.h"
#include "ai/neural_network.h"
#include "core/math_ops.h"

static int backprop_vector_is_finite(const sne_real *values, size_t count)
{
    size_t i = 0U;

    for (i = 0U; i < count; ++i) {
        if (!sne_is_finite(values[i])) {
            return 0;
        }
    }

    return 1;
}

static SneStatus output_delta(
    Network *network,
    const sne_real *target,
    size_t count,
    LossType loss_type)
{
    Layer *last = &network->layers[network->num_layers - 1U];
    size_t i = 0U;

    if (last->act_type == ACT_SOFTMAX) {
        if (loss_type != LOSS_CROSS_ENTROPY) {
            return SNE_ERR_INVALID_ARG;
        }

        for (i = 0U; i < count; ++i) {
            last->delta[i] = (last->a[i] - target[i]) / (sne_real)count;
        }

        return SNE_OK;
    }

    for (i = 0U; i < count; ++i) {
        sne_real grad = 0.0;
        sne_real slope = 0.0;
        SneStatus status = sne_loss_element_gradient(
            loss_type, last->a[i], target[i], count, &grad);

        if (status != SNE_OK) {
            return status;
        }

        status = sne_activation_derivative(
            last->act_type, last->z[i], last->a[i], &slope);

        if (status != SNE_OK) {
            return status;
        }

        last->delta[i] = grad * slope;
    }

    return SNE_OK;
}

static SneStatus hidden_delta(Network *network, size_t layer_index)
{
    Layer *layer = &network->layers[layer_index];
    const Layer *next = &network->layers[layer_index + 1U];
    size_t i = 0U;

    for (i = 0U; i < layer->output_size; ++i) {
        sne_real sum = 0.0;
        sne_real slope = 0.0;
        size_t j = 0U;
        SneStatus status = SNE_OK;

        for (j = 0U; j < next->output_size; ++j) {
            sum += next->weights[j * next->input_size + i] * next->delta[j];
        }

        status = sne_activation_derivative(
            layer->act_type, layer->z[i], layer->a[i], &slope);

        if (status != SNE_OK) {
            return status;
        }

        layer->delta[i] = sum * slope;
    }

    return SNE_OK;
}

SneStatus sne_network_backward(
    Network *network,
    const sne_real *target,
    size_t target_count,
    LossType loss_type)
{
    SneStatus status = SNE_OK;
    size_t last_index = 0U;
    size_t i = 0U;

    if (network == NULL || target == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sne_loss_type_is_valid(loss_type) != SNE_OK) {
        return SNE_ERR_INVALID_ARG;
    }

    status = sne_network_validate(network);

    if (status != SNE_OK) {
        return status;
    }

    last_index = network->num_layers - 1U;

    if (target_count != network->layers[last_index].output_size) {
        return SNE_ERR_INVALID_ARG;
    }

    if (!backprop_vector_is_finite(target, target_count)) {
        return SNE_ERR_INVALID_ARG;
    }

    status = output_delta(network, target, target_count, loss_type);

    if (status != SNE_OK) {
        return status;
    }

    for (i = last_index; i > 0U; --i) {
        status = hidden_delta(network, i - 1U);

        if (status != SNE_OK) {
            return status;
        }
    }

    return SNE_OK;
}

SneStatus sne_network_sgd_step(
    Network *network,
    const sne_real *input,
    size_t input_count,
    sne_real learning_rate)
{
    SneStatus status = SNE_OK;
    size_t i = 0U;

    if (network == NULL || input == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_network_validate(network);

    if (status != SNE_OK) {
        return status;
    }

    if (input_count != network->layers[0].input_size) {
        return SNE_ERR_INVALID_ARG;
    }

    if (!backprop_vector_is_finite(input, input_count)) {
        return SNE_ERR_INVALID_ARG;
    }

    if (!sne_is_finite(learning_rate) || learning_rate <= 0.0) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i < network->num_layers; ++i) {
        Layer *layer = &network->layers[i];
        const sne_real *prev = (i == 0U) ? input : network->layers[i - 1U].a;
        size_t out_index = 0U;

        for (out_index = 0U; out_index < layer->output_size; ++out_index) {
            sne_real step = learning_rate * layer->delta[out_index];
            size_t in_index = 0U;

            for (in_index = 0U; in_index < layer->input_size; ++in_index) {
                layer->weights[out_index * layer->input_size + in_index] -=
                    step * prev[in_index];
            }

            layer->biases[out_index] -= step;
        }
    }

    return SNE_OK;
}

SneStatus sne_network_train_step(
    Network *network,
    const sne_real *input,
    size_t input_count,
    const sne_real *target,
    size_t target_count,
    LossType loss_type,
    sne_real learning_rate,
    sne_real *out_loss)
{
    SneStatus status = SNE_OK;
    const sne_real *values = NULL;
    size_t count = 0U;
    sne_real loss = 0.0;

    if (network == NULL || input == NULL || target == NULL || out_loss == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (!sne_is_finite(learning_rate) || learning_rate <= 0.0) {
        return SNE_ERR_INVALID_ARG;
    }

    status = sne_network_forward(network, input, input_count);

    if (status != SNE_OK) {
        return status;
    }

    status = sne_network_output(network, &values, &count);

    if (status != SNE_OK) {
        return status;
    }

    status = sne_loss_value(loss_type, values, target, count, &loss);

    if (status != SNE_OK) {
        return status;
    }

    status = sne_network_backward(network, target, target_count, loss_type);

    if (status != SNE_OK) {
        return status;
    }

    status = sne_network_sgd_step(network, input, input_count, learning_rate);

    if (status != SNE_OK) {
        return status;
    }

    *out_loss = loss;
    return SNE_OK;
}
