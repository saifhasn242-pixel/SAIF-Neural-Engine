#include <stddef.h>
#include "ai/forward.h"
#include "ai/activation.h"
#include "ai/neural_network.h"
#include "core/math_ops.h"

static int vector_is_finite(const sne_real *values, size_t count)
{
    size_t i = 0U;

    for (i = 0U; i < count; ++i) {
        if (!sne_is_finite(values[i])) {
            return 0;
        }
    }

    return 1;
}

static void layer_affine(Layer *layer, const sne_real *prev)
{
    size_t out_index = 0U;
    size_t in_index = 0U;

    for (out_index = 0U; out_index < layer->output_size; ++out_index) {
        const sne_real *row = layer->weights + out_index * layer->input_size;
        sne_real sum = layer->biases[out_index];

        for (in_index = 0U; in_index < layer->input_size; ++in_index) {
            sum += row[in_index] * prev[in_index];
        }

        layer->z[out_index] = sum;
    }
}

SneStatus sne_network_forward(
    Network *network,
    const sne_real *input,
    size_t input_count)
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

    if (!vector_is_finite(input, input_count)) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i < network->num_layers; ++i) {
        Layer *layer = &network->layers[i];
        const sne_real *prev = (i == 0U) ? input : network->layers[i - 1U].a;

        layer_affine(layer, prev);

        status = sne_activation_apply_vector(
            layer->act_type, layer->z, layer->a, layer->output_size);

        if (status != SNE_OK) {
            return status;
        }
    }

    return SNE_OK;
}

SneStatus sne_network_output(
    const Network *network,
    const sne_real **out_values,
    size_t *out_count)
{
    const Layer *last = NULL;

    if (network == NULL || out_values == NULL || out_count == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (network->layers == NULL || network->num_layers == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    last = &network->layers[network->num_layers - 1U];

    if (last->a == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    *out_values = last->a;
    *out_count = last->output_size;
    return SNE_OK;
}
