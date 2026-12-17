#include <stddef.h>
#include "ai/neural_network.h"
#include "core/sne_memory.h"

static int activation_is_valid(ActivationType act_type)
{
    return act_type == ACT_RELU || act_type == ACT_SIGMOID ||
           act_type == ACT_SOFTMAX;
}

static void network_zero(Network *network)
{
    network->num_layers = 0U;
    network->layers = NULL;
}

void sne_network_destroy(Network *network)
{
    size_t i = 0U;

    if (network == NULL) {
        return;
    }

    if (network->layers != NULL) {
        for (i = 0U; i < network->num_layers; ++i) {
            SNE_SAFE_FREE(network->layers[i].weights);
            SNE_SAFE_FREE(network->layers[i].biases);
            SNE_SAFE_FREE(network->layers[i].z);
            SNE_SAFE_FREE(network->layers[i].a);
            SNE_SAFE_FREE(network->layers[i].delta);
        }
        SNE_SAFE_FREE(network->layers);
    }

    network_zero(network);
}

SneStatus sne_network_create(
    const size_t *layer_sizes,
    const ActivationType *acts,
    size_t num_layers,
    Network *out_network)
{
    SneStatus status = SNE_OK;
    size_t i = 0U;

    if (layer_sizes == NULL || acts == NULL || out_network == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    network_zero(out_network);

    if (num_layers == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i <= num_layers; ++i) {
        if (layer_sizes[i] == 0U) {
            return SNE_ERR_INVALID_ARG;
        }
    }

    for (i = 0U; i < num_layers; ++i) {
        if (!activation_is_valid(acts[i])) {
            return SNE_ERR_INVALID_ARG;
        }
    }

    for (i = 0U; i < num_layers; ++i) {
        size_t weight_count = 0U;

        if (sne_check_mul_overflow(
                layer_sizes[i + 1U], layer_sizes[i], &weight_count) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }
    }

    out_network->layers = (Layer *)sne_calloc(num_layers, sizeof(Layer), &status);

    if (out_network->layers == NULL) {
        network_zero(out_network);
        return status;
    }

    out_network->num_layers = num_layers;

    for (i = 0U; i < num_layers; ++i) {
        Layer *layer = &out_network->layers[i];
        size_t weight_count = 0U;

        layer->input_size = layer_sizes[i];
        layer->output_size = layer_sizes[i + 1U];
        layer->act_type = acts[i];

        if (sne_check_mul_overflow(
                layer->output_size, layer->input_size, &weight_count) != SNE_OK) {
            sne_network_destroy(out_network);
            return SNE_ERR_OVERFLOW;
        }

        layer->weights = (sne_real *)sne_calloc(
            weight_count, sizeof(sne_real), &status);

        if (layer->weights == NULL) {
            sne_network_destroy(out_network);
            return status;
        }

        layer->biases = (sne_real *)sne_calloc(
            layer->output_size, sizeof(sne_real), &status);

        if (layer->biases == NULL) {
            sne_network_destroy(out_network);
            return status;
        }

        layer->z = (sne_real *)sne_calloc(
            layer->output_size, sizeof(sne_real), &status);

        if (layer->z == NULL) {
            sne_network_destroy(out_network);
            return status;
        }

        layer->a = (sne_real *)sne_calloc(
            layer->output_size, sizeof(sne_real), &status);

        if (layer->a == NULL) {
            sne_network_destroy(out_network);
            return status;
        }

        layer->delta = (sne_real *)sne_calloc(
            layer->output_size, sizeof(sne_real), &status);

        if (layer->delta == NULL) {
            sne_network_destroy(out_network);
            return status;
        }
    }

    return SNE_OK;
}

SneStatus sne_network_validate(const Network *network)
{
    size_t i = 0U;

    if (network == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (network->num_layers == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (network->layers == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    for (i = 0U; i < network->num_layers; ++i) {
        const Layer *layer = &network->layers[i];
        size_t weight_count = 0U;

        if (layer->input_size == 0U || layer->output_size == 0U) {
            return SNE_ERR_INVALID_ARG;
        }

        if (!activation_is_valid(layer->act_type)) {
            return SNE_ERR_INVALID_ARG;
        }

        if (sne_check_mul_overflow(
                layer->output_size, layer->input_size, &weight_count) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }

        if (layer->weights == NULL || layer->biases == NULL ||
            layer->z == NULL || layer->a == NULL || layer->delta == NULL) {
            return SNE_ERR_NULL_PTR;
        }
    }

    return SNE_OK;
}

size_t sne_network_param_count(const Network *network)
{
    size_t total = 0U;
    size_t i = 0U;

    if (network == NULL || network->layers == NULL) {
        return 0U;
    }

    for (i = 0U; i < network->num_layers; ++i) {
        total += network->layers[i].output_size * network->layers[i].input_size;
        total += network->layers[i].output_size;
    }

    return total;
}

static SneStatus weight_offset(
    const Network *network,
    size_t layer_index,
    size_t out_index,
    size_t in_index,
    size_t *out_offset)
{
    const Layer *layer = NULL;

    if (network == NULL || out_offset == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (network->layers == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (layer_index >= network->num_layers) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    layer = &network->layers[layer_index];

    if (out_index >= layer->output_size || in_index >= layer->input_size) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    *out_offset = out_index * layer->input_size + in_index;
    return SNE_OK;
}

SneStatus sne_network_get_weight(
    const Network *network,
    size_t layer_index,
    size_t out_index,
    size_t in_index,
    sne_real *out_value)
{
    size_t offset = 0U;
    SneStatus status = SNE_OK;

    if (out_value == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = weight_offset(network, layer_index, out_index, in_index, &offset);

    if (status != SNE_OK) {
        return status;
    }

    if (network->layers[layer_index].weights == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    *out_value = network->layers[layer_index].weights[offset];
    return SNE_OK;
}

SneStatus sne_network_set_weight(
    Network *network,
    size_t layer_index,
    size_t out_index,
    size_t in_index,
    sne_real value)
{
    size_t offset = 0U;
    SneStatus status = SNE_OK;

    status = weight_offset(network, layer_index, out_index, in_index, &offset);

    if (status != SNE_OK) {
        return status;
    }

    if (network->layers[layer_index].weights == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    network->layers[layer_index].weights[offset] = value;
    return SNE_OK;
}
