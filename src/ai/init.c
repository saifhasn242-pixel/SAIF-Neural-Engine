#include "ai/init.h"

#include <math.h>

/*
 * SplitMix64. A small, fully specified 64-bit generator: no global state,
 * no library dependency, and identical output on every platform, which is
 * what makes a seeded initialization reproducible.
 */
#define SNE_INIT_GOLDEN 0x9E3779B97F4A7C15ULL
#define SNE_INIT_MIX_A  0xBF58476D1CE4E5B9ULL
#define SNE_INIT_MIX_B  0x94D049BB133111EBULL
#define SNE_INIT_TWO53  9007199254740992.0

static uint64_t sne_init_next(uint64_t *state)
{
    uint64_t z = (*state += SNE_INIT_GOLDEN);

    z = (z ^ (z >> 30)) * SNE_INIT_MIX_A;
    z = (z ^ (z >> 27)) * SNE_INIT_MIX_B;
    return z ^ (z >> 31);
}

/* Uniform in [0, 1) built from the top 53 bits, so every value is exact. */
static double sne_init_unit(uint64_t *state)
{
    uint64_t bits = sne_init_next(state) >> 11;

    return (double)bits / SNE_INIT_TWO53;
}

/* Uniform in [-limit, +limit). */
static double sne_init_symmetric(uint64_t *state, double limit)
{
    return (2.0 * sne_init_unit(state) - 1.0) * limit;
}

SneStatus sne_init_scheme_is_valid(InitScheme scheme)
{
    if (scheme == INIT_XAVIER_UNIFORM || scheme == INIT_HE_UNIFORM) {
        return SNE_OK;
    }

    return SNE_ERR_INVALID_ARG;
}

SneStatus sne_init_limit(
    InitScheme scheme,
    size_t fan_in,
    size_t fan_out,
    sne_real *out_limit
)
{
    double span = 0.0;
    double limit = 0.0;

    if (out_limit == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sne_init_scheme_is_valid(scheme) != SNE_OK) {
        return SNE_ERR_INVALID_ARG;
    }

    if (fan_in == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (scheme == INIT_XAVIER_UNIFORM) {
        if (fan_in > SIZE_MAX - fan_out) {
            return SNE_ERR_OVERFLOW;
        }
        span = (double)fan_in + (double)fan_out;
    } else {
        span = (double)fan_in;
    }

    limit = sqrt(6.0 / span);

    if (!isfinite(limit) || limit <= 0.0) {
        return SNE_ERR_INVALID_ARG;
    }

    *out_limit = limit;
    return SNE_OK;
}

SneStatus sne_network_init(Network *network, InitScheme scheme, uint64_t seed)
{
    size_t i = 0U;
    uint64_t state = seed;
    SneStatus status;

    if (network == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sne_init_scheme_is_valid(scheme) != SNE_OK) {
        return SNE_ERR_INVALID_ARG;
    }

    status = sne_network_validate(network);
    if (status != SNE_OK) {
        return status;
    }

    for (i = 0U; i < network->num_layers; ++i) {
        Layer *layer = &network->layers[i];
        size_t weight_count = layer->output_size * layer->input_size;
        size_t k = 0U;
        double limit = 0.0;

        status = sne_init_limit(scheme, layer->input_size, layer->output_size, &limit);
        if (status != SNE_OK) {
            return status;
        }

        for (k = 0U; k < weight_count; ++k) {
            layer->weights[k] = sne_init_symmetric(&state, limit);
        }

        for (k = 0U; k < layer->output_size; ++k) {
            layer->biases[k] = 0.0;
            layer->z[k] = 0.0;
            layer->a[k] = 0.0;
            layer->delta[k] = 0.0;
        }
    }

    return SNE_OK;
}

SneStatus sne_network_init_xavier(Network *network, uint64_t seed)
{
    return sne_network_init(network, INIT_XAVIER_UNIFORM, seed);
}

SneStatus sne_network_init_he(Network *network, uint64_t seed)
{
    return sne_network_init(network, INIT_HE_UNIFORM, seed);
}
