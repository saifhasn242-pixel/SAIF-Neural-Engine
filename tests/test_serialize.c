#include "ai/serialize.h"
#include "ai/neural_network.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int tests_passed = 0;

static void check(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "[FAIL] %s\n", message);
        exit(EXIT_FAILURE);
    }
    printf("[PASS] %s\n", message);
    ++tests_passed;
}

static SneStatus build_sample(Network *net)
{
    const size_t sizes[3] = {2U, 3U, 1U};
    const ActivationType acts[2] = {ACT_SIGMOID, ACT_SIGMOID};
    SneStatus status = SNE_OK;
    size_t out = 0U;
    size_t in = 0U;

    status = sne_network_create(sizes, acts, 2U, net);

    if (status != SNE_OK) {
        return status;
    }

    for (out = 0U; out < 3U && status == SNE_OK; ++out) {
        for (in = 0U; in < 2U && status == SNE_OK; ++in) {
            status = sne_network_set_weight(
                net, 0U, out, in, 0.25 * (sne_real)(out * 2U + in + 1U));
        }
    }

    if (status == SNE_OK) {
        status = sne_network_set_weight(net, 1U, 0U, 0U, 1.5);
    }
    if (status == SNE_OK) {
        status = sne_network_set_weight(net, 1U, 0U, 1U, -1.25);
    }
    if (status == SNE_OK) {
        status = sne_network_set_weight(net, 1U, 0U, 2U, 0.75);
    }

    if (status == SNE_OK) {
        net->layers[0].biases[0] = 0.5;
        net->layers[0].biases[1] = -0.5;
        net->layers[0].biases[2] = 0.125;
        net->layers[1].biases[0] = -0.25;
    }

    return status;
}

static int weights_equal(const Network *left, const Network *right)
{
    size_t i = 0U;

    if (left->num_layers != right->num_layers) {
        return 0;
    }

    for (i = 0U; i < left->num_layers; ++i) {
        const Layer *a = &left->layers[i];
        const Layer *b = &right->layers[i];
        size_t count = a->output_size * a->input_size;
        size_t k = 0U;

        if (a->input_size != b->input_size || a->output_size != b->output_size) {
            return 0;
        }

        for (k = 0U; k < count; ++k) {
            if (a->weights[k] != b->weights[k]) {
                return 0;
            }
        }
    }

    return 1;
}

static int biases_equal(const Network *left, const Network *right)
{
    size_t i = 0U;

    if (left->num_layers != right->num_layers) {
        return 0;
    }

    for (i = 0U; i < left->num_layers; ++i) {
        const Layer *a = &left->layers[i];
        const Layer *b = &right->layers[i];
        size_t k = 0U;

        if (a->output_size != b->output_size) {
            return 0;
        }

        for (k = 0U; k < a->output_size; ++k) {
            if (a->biases[k] != b->biases[k]) {
                return 0;
            }
        }
    }

    return 1;
}

static int scratch_zeroed(const Network *network)
{
    size_t i = 0U;

    for (i = 0U; i < network->num_layers; ++i) {
        const Layer *layer = &network->layers[i];
        size_t k = 0U;

        for (k = 0U; k < layer->output_size; ++k) {
            if (layer->z[k] != 0.0 || layer->a[k] != 0.0 || layer->delta[k] != 0.0) {
                return 0;
            }
        }
    }

    return 1;
}

static uint32_t fnv1a_copy(const unsigned char *data, size_t size)
{
    uint32_t hash = 2166136261u;
    size_t i = 0U;

    for (i = 0U; i < size; ++i) {
        hash ^= (uint32_t)data[i];
        hash *= 16777619u;
    }

    return hash;
}

static void fix_checksum(unsigned char *buffer, size_t size)
{
    uint32_t hash = fnv1a_copy(buffer, size - 4U);
    size_t i = 0U;

    for (i = 0U; i < 4U; ++i) {
        buffer[size - 4U + i] = (unsigned char)((hash >> (8U * i)) & 0xFFu);
    }
}

static void write_nan(unsigned char *dest)
{
    const uint64_t bits = 0x7FF8000000000000ULL;
    size_t i = 0U;

    for (i = 0U; i < 8U; ++i) {
        dest[i] = (unsigned char)((bits >> (8U * i)) & 0xFFu);
    }
}

static void test_size(void)
{
    const size_t small_sizes[2] = {1U, 1U};
    const ActivationType small_acts[1] = {ACT_SIGMOID};
    Network net;
    Network small;
    Network zeroed;
    size_t size = 0U;

    zeroed.num_layers = 0U;
    zeroed.layers = NULL;

    check(build_sample(&net) == SNE_OK &&
          sne_network_serialized_size(&net, &size) == SNE_OK &&
          size == 144U,
          "size: a 2 -> 3 -> 1 network needs 144 bytes");

    check(sne_network_create(small_sizes, small_acts, 1U, &small) == SNE_OK &&
          sne_network_serialized_size(&small, &size) == SNE_OK &&
          size == 44U,
          "size: a 1 -> 1 network needs 44 bytes");

    check(sne_network_serialized_size(NULL, &size) == SNE_ERR_NULL_PTR,
          "size: rejects a NULL network");
    check(sne_network_serialized_size(&net, NULL) == SNE_ERR_NULL_PTR,
          "size: rejects a NULL out_size");
    check(sne_network_serialized_size(&zeroed, &size) == SNE_ERR_INVALID_ARG,
          "size: rejects a zeroed network");

    sne_network_destroy(&net);
    sne_network_destroy(&small);
}

static void test_buffer_roundtrip(void)
{
    Network net;
    Network loaded;
    unsigned char buffer[256];
    size_t written = 0U;

    check(build_sample(&net) == SNE_OK, "buffer: the sample network is built");
    check(sne_network_serialize(&net, buffer, sizeof(buffer), &written) == SNE_OK &&
          written == 144U,
          "buffer: the network serializes to 144 bytes");
    check(buffer[0] == (unsigned char)'S' && buffer[1] == (unsigned char)'N' &&
          buffer[2] == (unsigned char)'E' && buffer[3] == (unsigned char)'1',
          "buffer: the magic is SNE1");
    check(buffer[4] == 1U && buffer[5] == 0U && buffer[6] == 0U && buffer[7] == 0U,
          "buffer: the version is one");
    check(buffer[8] == 2U && buffer[9] == 0U && buffer[10] == 0U && buffer[11] == 0U,
          "buffer: the layer count is two");
    check(sne_network_deserialize(buffer, written, &loaded) == SNE_OK,
          "buffer: the buffer deserializes");
    check(loaded.num_layers == 2U, "buffer: the loaded layer count is two");
    check(loaded.layers[0].input_size == 2U && loaded.layers[0].output_size == 3U,
          "buffer: layer 0 is 2 -> 3");
    check(loaded.layers[1].input_size == 3U && loaded.layers[1].output_size == 1U,
          "buffer: layer 1 is 3 -> 1");
    check(loaded.layers[0].act_type == ACT_SIGMOID &&
          loaded.layers[1].act_type == ACT_SIGMOID,
          "buffer: the activation types survive");
    check(weights_equal(&net, &loaded), "buffer: every weight survives");
    check(biases_equal(&net, &loaded), "buffer: every bias survives");
    check(scratch_zeroed(&loaded), "buffer: the scratch buffers start zeroed");
    check(sne_network_validate(&loaded) == SNE_OK, "buffer: the loaded network is valid");
    check(sne_network_param_count(&loaded) == sne_network_param_count(&net),
          "buffer: the parameter count matches");

    sne_network_destroy(&net);
    sne_network_destroy(&loaded);
}

static void test_file_roundtrip(void)
{
    const char *path = "test_serialize_tmp.sne";
    Network net;
    Network loaded;

    check(build_sample(&net) == SNE_OK && sne_network_save(&net, path) == SNE_OK,
          "file: the network is saved");
    check(sne_network_load(path, &loaded) == SNE_OK,
          "file: the network is loaded");
    check(weights_equal(&net, &loaded), "file: every weight survives the file");
    check(biases_equal(&net, &loaded), "file: every bias survives the file");
    check(sne_network_validate(&loaded) == SNE_OK,
          "file: the loaded network is valid");

    sne_network_destroy(&net);
    sne_network_destroy(&loaded);
    (void)remove(path);
}

static void test_file_rejects(void)
{
    Network net;
    Network loaded;

    loaded.num_layers = 0U;
    loaded.layers = NULL;

    check(build_sample(&net) == SNE_OK, "file: the sample network is built");
    check(sne_network_save(NULL, "x.sne") == SNE_ERR_NULL_PTR,
          "file: save rejects a NULL network");
    check(sne_network_save(&net, NULL) == SNE_ERR_NULL_PTR,
          "file: save rejects a NULL path");
    check(sne_network_save(&net, "no_such_dir/x.sne") == SNE_ERR_FILE_IO,
          "file: saving into a missing directory fails");
    check(sne_network_load("no_such_file.sne", &loaded) == SNE_ERR_FILE_IO,
          "file: loading a missing file fails");
    check(sne_network_load(NULL, &loaded) == SNE_ERR_NULL_PTR,
          "file: load rejects a NULL path");
    check(sne_network_load("no_such_file.sne", NULL) == SNE_ERR_NULL_PTR,
          "file: load rejects a NULL out_network");

    sne_network_destroy(&net);
}

static void test_serialize_rejects(void)
{
    Network net;
    Network zeroed;
    unsigned char buffer[256];
    size_t written = 0U;

    zeroed.num_layers = 0U;
    zeroed.layers = NULL;

    check(build_sample(&net) == SNE_OK, "serialize: the sample network is built");
    check(sne_network_serialize(NULL, buffer, sizeof(buffer), &written) == SNE_ERR_NULL_PTR,
          "serialize: rejects a NULL network");
    check(sne_network_serialize(&net, NULL, sizeof(buffer), &written) == SNE_ERR_NULL_PTR,
          "serialize: rejects a NULL buffer");
    check(sne_network_serialize(&net, buffer, sizeof(buffer), NULL) == SNE_ERR_NULL_PTR,
          "serialize: rejects a NULL out_written");
    check(sne_network_serialize(&net, buffer, 143U, &written) == SNE_ERR_OUT_OF_RANGE,
          "serialize: rejects a buffer that is one byte short");
    check(sne_network_serialize(&zeroed, buffer, sizeof(buffer), &written) == SNE_ERR_INVALID_ARG,
          "serialize: rejects a zeroed network");

    net.layers[0].weights[0] = NAN;

    check(sne_network_serialize(&net, buffer, sizeof(buffer), &written) == SNE_ERR_INVALID_ARG,
          "serialize: rejects a non-finite weight");

    sne_network_destroy(&net);
}

static void test_deserialize_rejects(void)
{
    Network net;
    Network loaded;
    unsigned char good[256];
    unsigned char bad[256];
    size_t written = 0U;

    loaded.num_layers = 0U;
    loaded.layers = NULL;

    check(build_sample(&net) == SNE_OK &&
          sne_network_serialize(&net, good, sizeof(good), &written) == SNE_OK &&
          written == 144U,
          "deserialize: a valid buffer is prepared");

    check(sne_network_deserialize(NULL, written, &loaded) == SNE_ERR_NULL_PTR,
          "deserialize: rejects a NULL buffer");
    check(sne_network_deserialize(good, written, NULL) == SNE_ERR_NULL_PTR,
          "deserialize: rejects a NULL out_network");
    check(sne_network_deserialize(good, 15U, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a buffer shorter than the header");

    memcpy(bad, good, written);
    bad[0] = (unsigned char)'X';
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a bad magic");

    memcpy(bad, good, written);
    bad[4] = 2U;
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a bad version");

    memcpy(bad, good, written);
    bad[8] = 0U;
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a zero layer count");

    memcpy(bad, good, written);
    bad[8] = 1U;
    bad[9] = 4U;
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects more layers than the limit");

    memcpy(bad, good, written);
    bad[12] = 0U;
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a zero input size");

    memcpy(bad, good, written);
    bad[28] = 0U;
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a zero output size");

    memcpy(bad, good, written);
    bad[20] = 9U;
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects an unknown activation");

    memcpy(bad, good, written);
    bad[24] = 4U;
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a broken layer chain");

    check(sne_network_deserialize(good, 143U, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a truncated payload");

    memcpy(bad, good, written);
    bad[143] ^= 0xFFU;
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a checksum mismatch");

    memcpy(bad, good, written);
    write_nan(bad + 36);
    fix_checksum(bad, written);
    check(sne_network_deserialize(bad, written, &loaded) == SNE_ERR_INVALID_FORMAT,
          "deserialize: rejects a non-finite weight");

    memcpy(bad, good, written);
    bad[143] ^= 0xFFU;
    (void)sne_network_deserialize(bad, written, &loaded);
    check(loaded.num_layers == 0U && loaded.layers == NULL,
          "deserialize: a failure leaves the output zeroed");

    sne_network_destroy(&net);
}

int main(void)
{
    printf("=== Running Serialization Unit Tests ===\n");
    test_size();
    test_buffer_roundtrip();
    test_file_roundtrip();
    test_file_rejects();
    test_serialize_rejects();
    test_deserialize_rejects();
    printf("=== All Serialization Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
