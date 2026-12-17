#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ai/serialize.h"
#include "core/sne_memory.h"

_Static_assert(sizeof(sne_real) == sizeof(uint64_t),
               "the .sne format stores 64-bit IEEE-754 parameters");

static void write_u32(unsigned char *dest, uint32_t value)
{
    dest[0] = (unsigned char)(value & 0xFFu);
    dest[1] = (unsigned char)((value >> 8) & 0xFFu);
    dest[2] = (unsigned char)((value >> 16) & 0xFFu);
    dest[3] = (unsigned char)((value >> 24) & 0xFFu);
}

static uint32_t read_u32(const unsigned char *src)
{
    return (uint32_t)src[0] |
           ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) |
           ((uint32_t)src[3] << 24);
}

static void write_f64(unsigned char *dest, sne_real value)
{
    uint64_t bits = 0U;
    size_t i = 0U;

    memcpy(&bits, &value, sizeof(bits));

    for (i = 0U; i < 8U; ++i) {
        dest[i] = (unsigned char)((bits >> (8U * i)) & 0xFFu);
    }
}

static sne_real read_f64(const unsigned char *src)
{
    uint64_t bits = 0U;
    sne_real value = 0.0;
    size_t i = 0U;

    for (i = 0U; i < 8U; ++i) {
        bits |= (uint64_t)src[i] << (8U * i);
    }

    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t fnv1a(const unsigned char *data, size_t size)
{
    uint32_t hash = 2166136261u;
    size_t i = 0U;

    for (i = 0U; i < size; ++i) {
        hash ^= (uint32_t)data[i];
        hash *= 16777619u;
    }

    return hash;
}

static SneStatus add_size(size_t left, size_t right, size_t *out_total)
{
    if (out_total == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (left > SIZE_MAX - right) {
        return SNE_ERR_OVERFLOW;
    }

    *out_total = left + right;
    return SNE_OK;
}

static SneStatus payload_from_layers(const Network *network, size_t *out_payload)
{
    size_t total = 0U;
    size_t i = 0U;

    for (i = 0U; i < network->num_layers; ++i) {
        const Layer *layer = &network->layers[i];
        size_t weight_count = 0U;

        if (sne_check_mul_overflow(
                layer->output_size, layer->input_size, &weight_count) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }

        if (add_size(total, weight_count, &total) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }

        if (add_size(total, layer->output_size, &total) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }
    }

    *out_payload = total;
    return SNE_OK;
}

static SneStatus payload_from_sizes(
    const size_t *sizes,
    size_t num_layers,
    size_t *out_payload)
{
    size_t total = 0U;
    size_t i = 0U;

    for (i = 0U; i < num_layers; ++i) {
        size_t weight_count = 0U;

        if (sne_check_mul_overflow(sizes[i + 1U], sizes[i], &weight_count) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }

        if (add_size(total, weight_count, &total) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }

        if (add_size(total, sizes[i + 1U], &total) != SNE_OK) {
            return SNE_ERR_OVERFLOW;
        }
    }

    *out_payload = total;
    return SNE_OK;
}

SneStatus sne_network_serialized_size(const Network *network, size_t *out_size)
{
    SneStatus status = SNE_OK;
    size_t payload = 0U;
    size_t layer_bytes = 0U;
    size_t payload_bytes = 0U;
    size_t total = 0U;
    size_t i = 0U;

    if (network == NULL || out_size == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_network_validate(network);

    if (status != SNE_OK) {
        return status;
    }

    if (network->num_layers > (size_t)SNE_SERIALIZE_MAX_LAYERS) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    for (i = 0U; i < network->num_layers; ++i) {
        const Layer *layer = &network->layers[i];

        if ((size_t)(uint32_t)layer->input_size != layer->input_size ||
            (size_t)(uint32_t)layer->output_size != layer->output_size) {
            return SNE_ERR_OVERFLOW;
        }
    }

    status = payload_from_layers(network, &payload);

    if (status != SNE_OK) {
        return status;
    }

    if (sne_check_mul_overflow(
            network->num_layers, SNE_SERIALIZE_LAYER_SIZE, &layer_bytes) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    if (sne_check_mul_overflow(payload, sizeof(sne_real), &payload_bytes) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    total = SNE_SERIALIZE_HEADER_SIZE;

    if (add_size(total, layer_bytes, &total) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    if (add_size(total, payload_bytes, &total) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    if (add_size(total, SNE_SERIALIZE_TRAILER_SIZE, &total) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    *out_size = total;
    return SNE_OK;
}

SneStatus sne_network_serialize(
    const Network *network,
    unsigned char *buffer,
    size_t buffer_size,
    size_t *out_written)
{
    SneStatus status = SNE_OK;
    size_t needed = 0U;
    size_t offset = 0U;
    size_t i = 0U;

    if (network == NULL || buffer == NULL || out_written == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_network_serialized_size(network, &needed);

    if (status != SNE_OK) {
        return status;
    }

    if (buffer_size < needed) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    write_u32(buffer + offset, SNE_SERIALIZE_MAGIC);
    offset += 4U;
    write_u32(buffer + offset, SNE_SERIALIZE_VERSION);
    offset += 4U;
    write_u32(buffer + offset, (uint32_t)network->num_layers);
    offset += 4U;

    for (i = 0U; i < network->num_layers; ++i) {
        const Layer *layer = &network->layers[i];

        write_u32(buffer + offset, (uint32_t)layer->input_size);
        offset += 4U;
        write_u32(buffer + offset, (uint32_t)layer->output_size);
        offset += 4U;
        write_u32(buffer + offset, (uint32_t)layer->act_type);
        offset += 4U;
    }

    for (i = 0U; i < network->num_layers; ++i) {
        const Layer *layer = &network->layers[i];
        size_t weight_count = layer->output_size * layer->input_size;
        size_t k = 0U;

        for (k = 0U; k < weight_count; ++k) {
            if (!isfinite(layer->weights[k])) {
                return SNE_ERR_INVALID_ARG;
            }
            write_f64(buffer + offset, layer->weights[k]);
            offset += 8U;
        }

        for (k = 0U; k < layer->output_size; ++k) {
            if (!isfinite(layer->biases[k])) {
                return SNE_ERR_INVALID_ARG;
            }
            write_f64(buffer + offset, layer->biases[k]);
            offset += 8U;
        }
    }

    write_u32(buffer + offset, fnv1a(buffer, offset));
    offset += 4U;

    *out_written = offset;
    return SNE_OK;
}

SneStatus sne_network_deserialize(
    const unsigned char *buffer,
    size_t buffer_size,
    Network *out_network)
{
    SneStatus status = SNE_OK;
    size_t num_layers = 0U;
    size_t descriptor_bytes = 0U;
    size_t payload = 0U;
    size_t payload_bytes = 0U;
    size_t total = 0U;
    size_t offset = 0U;
    size_t previous_output = 0U;
    size_t i = 0U;
    size_t *sizes = NULL;
    ActivationType *acts = NULL;

    if (buffer == NULL || out_network == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    out_network->num_layers = 0U;
    out_network->layers = NULL;

    if (buffer_size < SNE_SERIALIZE_HEADER_SIZE + SNE_SERIALIZE_TRAILER_SIZE) {
        return SNE_ERR_INVALID_FORMAT;
    }

    if (read_u32(buffer) != SNE_SERIALIZE_MAGIC) {
        return SNE_ERR_INVALID_FORMAT;
    }

    if (read_u32(buffer + 4U) != SNE_SERIALIZE_VERSION) {
        return SNE_ERR_INVALID_FORMAT;
    }

    num_layers = (size_t)read_u32(buffer + 8U);

    if (num_layers == 0U || num_layers > (size_t)SNE_SERIALIZE_MAX_LAYERS) {
        return SNE_ERR_INVALID_FORMAT;
    }

    if (sne_check_mul_overflow(
            num_layers, SNE_SERIALIZE_LAYER_SIZE, &descriptor_bytes) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    total = SNE_SERIALIZE_HEADER_SIZE;

    if (add_size(total, descriptor_bytes, &total) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    if (add_size(total, SNE_SERIALIZE_TRAILER_SIZE, &total) != SNE_OK) {
        return SNE_ERR_OVERFLOW;
    }

    if (buffer_size < total) {
        return SNE_ERR_INVALID_FORMAT;
    }

    sizes = (size_t *)sne_alloc(num_layers + 1U, sizeof(size_t), &status);

    if (sizes == NULL) {
        return status;
    }

    acts = (ActivationType *)sne_alloc(num_layers, sizeof(ActivationType), &status);

    if (acts == NULL) {
        SNE_SAFE_FREE(sizes);
        return status;
    }

    offset = SNE_SERIALIZE_HEADER_SIZE;

    for (i = 0U; i < num_layers; ++i) {
        uint32_t input_size = read_u32(buffer + offset);
        uint32_t output_size = 0U;
        uint32_t act_type = 0U;

        offset += 4U;
        output_size = read_u32(buffer + offset);
        offset += 4U;
        act_type = read_u32(buffer + offset);
        offset += 4U;

        if (input_size == 0U || output_size == 0U) {
            status = SNE_ERR_INVALID_FORMAT;
            goto fail;
        }

        if (act_type > (uint32_t)ACT_SOFTMAX) {
            status = SNE_ERR_INVALID_FORMAT;
            goto fail;
        }

        if (i > 0U && (size_t)input_size != previous_output) {
            status = SNE_ERR_INVALID_FORMAT;
            goto fail;
        }

        sizes[i] = (size_t)input_size;
        sizes[i + 1U] = (size_t)output_size;
        acts[i] = (ActivationType)act_type;
        previous_output = (size_t)output_size;
    }

    status = payload_from_sizes(sizes, num_layers, &payload);

    if (status != SNE_OK) {
        goto fail;
    }

    if (sne_check_mul_overflow(payload, sizeof(sne_real), &payload_bytes) != SNE_OK) {
        status = SNE_ERR_OVERFLOW;
        goto fail;
    }

    if (add_size(total, payload_bytes, &total) != SNE_OK) {
        status = SNE_ERR_OVERFLOW;
        goto fail;
    }

    if (buffer_size < total) {
        status = SNE_ERR_INVALID_FORMAT;
        goto fail;
    }

    if (read_u32(buffer + total - 4U) != fnv1a(buffer, total - 4U)) {
        status = SNE_ERR_INVALID_FORMAT;
        goto fail;
    }

    status = sne_network_create(sizes, acts, num_layers, out_network);

    if (status != SNE_OK) {
        goto fail;
    }

    offset = SNE_SERIALIZE_HEADER_SIZE + descriptor_bytes;

    for (i = 0U; i < num_layers; ++i) {
        Layer *layer = &out_network->layers[i];
        size_t weight_count = layer->output_size * layer->input_size;
        size_t k = 0U;

        for (k = 0U; k < weight_count; ++k) {
            sne_real value = read_f64(buffer + offset);

            offset += 8U;

            if (!isfinite(value)) {
                status = SNE_ERR_INVALID_FORMAT;
                goto fail;
            }

            layer->weights[k] = value;
        }

        for (k = 0U; k < layer->output_size; ++k) {
            sne_real value = read_f64(buffer + offset);

            offset += 8U;

            if (!isfinite(value)) {
                status = SNE_ERR_INVALID_FORMAT;
                goto fail;
            }

            layer->biases[k] = value;
        }
    }

    SNE_SAFE_FREE(sizes);
    SNE_SAFE_FREE(acts);
    return SNE_OK;

fail:
    SNE_SAFE_FREE(sizes);
    SNE_SAFE_FREE(acts);
    sne_network_destroy(out_network);
    return status;
}

SneStatus sne_network_save(const Network *network, const char *path)
{
    SneStatus status = SNE_OK;
    size_t needed = 0U;
    size_t written = 0U;
    unsigned char *buffer = NULL;
    FILE *file = NULL;

    if (network == NULL || path == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_network_serialized_size(network, &needed);

    if (status != SNE_OK) {
        return status;
    }

    buffer = (unsigned char *)sne_alloc(needed, 1U, &status);

    if (buffer == NULL) {
        return status;
    }

    status = sne_network_serialize(network, buffer, needed, &written);

    if (status != SNE_OK) {
        SNE_SAFE_FREE(buffer);
        return status;
    }

    file = fopen(path, "wb");

    if (file == NULL) {
        SNE_SAFE_FREE(buffer);
        return SNE_ERR_FILE_IO;
    }

    if (fwrite(buffer, 1U, written, file) != written) {
        (void)fclose(file);
        SNE_SAFE_FREE(buffer);
        return SNE_ERR_FILE_IO;
    }

    if (fclose(file) != 0) {
        SNE_SAFE_FREE(buffer);
        return SNE_ERR_FILE_IO;
    }

    SNE_SAFE_FREE(buffer);
    return SNE_OK;
}

SneStatus sne_network_load(const char *path, Network *out_network)
{
    SneStatus status = SNE_OK;
    FILE *file = NULL;
    long file_size = 0L;
    size_t size = 0U;
    size_t read_count = 0U;
    unsigned char *buffer = NULL;

    if (path == NULL || out_network == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    out_network->num_layers = 0U;
    out_network->layers = NULL;

    file = fopen(path, "rb");

    if (file == NULL) {
        return SNE_ERR_FILE_IO;
    }

    if (fseek(file, 0L, SEEK_END) != 0) {
        (void)fclose(file);
        return SNE_ERR_FILE_IO;
    }

    file_size = ftell(file);

    if (file_size < 0L) {
        (void)fclose(file);
        return SNE_ERR_FILE_IO;
    }

    if (fseek(file, 0L, SEEK_SET) != 0) {
        (void)fclose(file);
        return SNE_ERR_FILE_IO;
    }

    size = (size_t)file_size;

    if (size == 0U) {
        (void)fclose(file);
        return SNE_ERR_INVALID_FORMAT;
    }

    buffer = (unsigned char *)sne_alloc(size, 1U, &status);

    if (buffer == NULL) {
        (void)fclose(file);
        return status;
    }

    read_count = fread(buffer, 1U, size, file);
    (void)fclose(file);

    if (read_count != size) {
        SNE_SAFE_FREE(buffer);
        return SNE_ERR_FILE_IO;
    }

    status = sne_network_deserialize(buffer, size, out_network);
    SNE_SAFE_FREE(buffer);
    return status;
}
