#ifndef SNE_AI_SERIALIZE_H
#define SNE_AI_SERIALIZE_H

#include <stddef.h>
#include "ai/neural_network.h"
#include "core/sne_core.h"

/*
 * Stage 5.5 - binary .sne persistence.
 *
 * Layout, every integer little endian and every parameter an IEEE-754
 * binary64 written as its 64 raw bits:
 *
 *   offset 0    4                magic "SNE1"
 *   offset 4    4                format version, currently 1
 *   offset 8    4                num_layers
 *   offset 12   12 * num_layers  per layer: input_size, output_size, act_type
 *   ...         8 * payload      per layer: weights row major, then biases
 *   last 4      4                FNV-1a 32 checksum of every preceding byte
 *
 * payload = sum over layers of (output_size * input_size + output_size).
 *
 * The reader validates the magic, the version, the layer count, every
 * layer size, every activation, the chain input_size[i + 1] ==
 * output_size[i], the total length, the checksum and the finiteness of
 * every parameter before it hands a Network back. A failed load leaves the
 * output Network zeroed, so sne_network_destroy stays safe on it.
 *
 * The writer rejects a Network that does not validate, a layer size that
 * does not fit in 32 bits, and any non-finite weight or bias.
 */

#define SNE_SERIALIZE_MAGIC 0x31454E53u
#define SNE_SERIALIZE_VERSION 1u
#define SNE_SERIALIZE_MAX_LAYERS 1024u
#define SNE_SERIALIZE_HEADER_SIZE 12u
#define SNE_SERIALIZE_LAYER_SIZE 12u
#define SNE_SERIALIZE_TRAILER_SIZE 4u

SneStatus sne_network_serialized_size(
    const Network *network,
    size_t *out_size
);

SneStatus sne_network_serialize(
    const Network *network,
    unsigned char *buffer,
    size_t buffer_size,
    size_t *out_written
);

SneStatus sne_network_deserialize(
    const unsigned char *buffer,
    size_t buffer_size,
    Network *out_network
);

SneStatus sne_network_save(
    const Network *network,
    const char *path
);

SneStatus sne_network_load(
    const char *path,
    Network *out_network
);

#endif /* SNE_AI_SERIALIZE_H */
