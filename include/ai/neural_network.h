#ifndef SNE_NEURAL_NETWORK_H
#define SNE_NEURAL_NETWORK_H

#include <stddef.h>
#include "ai/nn_types.h"
#include "core/sne_core.h"

/*
 * Stage 5.1 - network core.
 *
 * layer_sizes holds (num_layers + 1) widths, starting with the input width.
 * acts holds num_layers entries; acts[i] is the activation of layer i.
 * Layer i therefore has input_size  = layer_sizes[i]
 *                  output_size = layer_sizes[i + 1]
 * and owns weights[output_size * input_size] stored row major as
 * weights[out * input_size + in].
 *
 * Every buffer is zero-initialized. No activation, forward pass,
 * initialization, training or serialization lives here.
 */

SneStatus sne_network_create(
    const size_t *layer_sizes,
    const ActivationType *acts,
    size_t num_layers,
    Network *out_network
);

void sne_network_destroy(Network *network);

SneStatus sne_network_validate(const Network *network);

size_t sne_network_param_count(const Network *network);

SneStatus sne_network_get_weight(
    const Network *network,
    size_t layer_index,
    size_t out_index,
    size_t in_index,
    sne_real *out_value
);

SneStatus sne_network_set_weight(
    Network *network,
    size_t layer_index,
    size_t out_index,
    size_t in_index,
    sne_real value
);

#endif /* SNE_NEURAL_NETWORK_H */
