#ifndef SNE_FORWARD_H
#define SNE_FORWARD_H

#include <stddef.h>
#include "ai/nn_types.h"
#include "core/sne_core.h"

/*
 * Stage 5.2 - forward propagation.
 *
 * sne_network_forward runs the network over one input vector:
 *   layer 0   : z = W * input + b,          a = act(z)
 *   layer i>0 : z = W * layers[i-1].a + b,  a = act(z)
 *
 * input_count must equal layers[0].input_size. The network is validated
 * before any buffer is touched, so a malformed network is rejected first.
 * On error the z and a buffers may hold partial values and must not be read.
 */

SneStatus sne_network_forward(
    Network *network,
    const sne_real *input,
    size_t input_count
);

/*
 * Points *out_values at the last layer activation buffer and stores its
 * width in *out_count. The pointer stays valid until the next forward pass
 * or until the network is destroyed.
 */
SneStatus sne_network_output(
    const Network *network,
    const sne_real **out_values,
    size_t *out_count
);

#endif /* SNE_FORWARD_H */
