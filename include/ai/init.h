#ifndef SNE_AI_INIT_H
#define SNE_AI_INIT_H

#include <stddef.h>
#include <stdint.h>
#include "ai/neural_network.h"
#include "core/sne_core.h"

/*
 * Stage 5.3 - parameter initialization.
 *
 * Two uniform schemes are supported, both driven by a caller supplied seed
 * so that a run is reproducible bit for bit:
 *
 *   INIT_XAVIER_UNIFORM : limit = sqrt(6 / (fan_in + fan_out))
 *   INIT_HE_UNIFORM     : limit = sqrt(6 / fan_in)
 *
 * Weights are drawn uniformly from [-limit, +limit). Biases, z, a and delta
 * are set to zero. The network is validated before any weight is written,
 * so a rejected network is left untouched.
 */

typedef enum {
    INIT_XAVIER_UNIFORM = 0,
    INIT_HE_UNIFORM = 1
} InitScheme;

SneStatus sne_init_scheme_is_valid(InitScheme scheme);

SneStatus sne_init_limit(
    InitScheme scheme,
    size_t fan_in,
    size_t fan_out,
    sne_real *out_limit
);

SneStatus sne_network_init(
    Network *network,
    InitScheme scheme,
    uint64_t seed
);

SneStatus sne_network_init_xavier(Network *network, uint64_t seed);

SneStatus sne_network_init_he(Network *network, uint64_t seed);

#endif /* SNE_AI_INIT_H */
