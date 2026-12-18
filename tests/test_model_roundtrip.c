#include "ai/model_roundtrip.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ai/serialize.h"
#include "core/sne_memory.h"

static int tests_passed = 0;

static const char k_temp_path[] = "test_roundtrip_model.sne";
static const char k_missing_path[] = "no_such_model_file.sne";

static void check(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "[FAIL] %s\n", message);
        exit(EXIT_FAILURE);
    }
    printf("[PASS] %s\n", message);
    ++tests_passed;
}

static int file_exists(const char *path)
{
    FILE *file = fopen(path, "rb");

    if (file == NULL) {
        return 0;
    }

    fclose(file);

    return 1;
}

static void test_default_path(void)
{
    const char *path = sne_roundtrip_default_path();

    check(path != NULL, "path: the default path is exposed");
    check(strcmp(path, "models/xor.sne") == 0,
          "path: the default path is models/xor.sne");
    check(sne_roundtrip_default_path() == path,
          "path: the pointer is stable across calls");
}

static void test_arguments(void)
{
    SneXorConfig config;
    SneXorResult result;
    SneRoundtripResult roundtrip;
    Network net;
    size_t size = 0U;

    sne_xor_default_config(&config);

    net.num_layers = 0U;
    net.layers = NULL;

    check(sne_roundtrip_train_and_save(NULL, k_temp_path, &result, &size) == SNE_ERR_NULL_PTR,
          "arguments: train_and_save rejects a NULL config");
    check(sne_roundtrip_train_and_save(&config, NULL, &result, &size) == SNE_ERR_NULL_PTR,
          "arguments: train_and_save rejects a NULL path");
    check(sne_roundtrip_train_and_save(&config, k_temp_path, NULL, &size) == SNE_ERR_NULL_PTR,
          "arguments: train_and_save rejects a NULL result");
    check(sne_roundtrip_train_and_save(&config, k_temp_path, &result, NULL) == SNE_ERR_NULL_PTR,
          "arguments: train_and_save rejects a NULL size");

    config.epochs = 0U;
    check(sne_roundtrip_train_and_save(&config, k_temp_path, &result, &size) == SNE_ERR_INVALID_ARG,
          "arguments: train_and_save rejects an invalid config");
    sne_xor_default_config(&config);

    check(sne_roundtrip_load_and_evaluate(NULL, &result, &size) == SNE_ERR_NULL_PTR,
          "arguments: load_and_evaluate rejects a NULL path");
    check(sne_roundtrip_load_and_evaluate(k_temp_path, NULL, &size) == SNE_ERR_NULL_PTR,
          "arguments: load_and_evaluate rejects a NULL result");
    check(sne_roundtrip_load_and_evaluate(k_temp_path, &result, NULL) == SNE_ERR_NULL_PTR,
          "arguments: load_and_evaluate rejects a NULL count");
    check(sne_roundtrip_load_and_evaluate(k_missing_path, &result, &size) == SNE_ERR_FILE_IO,
          "arguments: load_and_evaluate reports a missing file");

    check(sne_roundtrip_run(NULL, k_temp_path, &roundtrip) == SNE_ERR_NULL_PTR,
          "arguments: run rejects a NULL config");
    check(sne_roundtrip_run(&config, NULL, &roundtrip) == SNE_ERR_NULL_PTR,
          "arguments: run rejects a NULL path");
    check(sne_roundtrip_run(&config, k_temp_path, NULL) == SNE_ERR_NULL_PTR,
          "arguments: run rejects a NULL result");

    check(sne_roundtrip_corrupt_file(NULL, 0U, &net) == SNE_ERR_NULL_PTR,
          "arguments: corrupt_file rejects a NULL path");
    check(sne_roundtrip_corrupt_file(k_temp_path, 0U, NULL) == SNE_ERR_NULL_PTR,
          "arguments: corrupt_file rejects a NULL network");
    check(sne_roundtrip_corrupt_file(k_missing_path, 0U, &net) == SNE_ERR_FILE_IO,
          "arguments: corrupt_file reports a missing file");
}

static void test_train_and_save(void)
{
    SneXorConfig config;
    SneXorResult trained;
    size_t size = 0U;

    sne_xor_default_config(&config);

    check(sne_roundtrip_train_and_save(&config, k_temp_path, &trained, &size) == SNE_OK,
          "save: the default run trains and saves");
    check(size == SNE_ROUNDTRIP_EXPECTED_SIZE && size == 176U,
          "save: the file is one hundred and seventy six bytes");
    check(file_exists(k_temp_path), "save: the file exists on disk");
    check(trained.correct == SNE_XOR_SAMPLE_COUNT,
          "save: all four samples are classified correctly");
    check(trained.final_loss < 1e-3,
          "save: the final loss is below one thousandth");
}

static void test_load(void)
{
    SneXorConfig config;
    SneXorResult trained;
    SneXorResult reloaded;
    size_t size = 0U;
    size_t params = 0U;
    size_t i = 0U;
    int identical = 1;

    sne_xor_default_config(&config);

    check(sne_roundtrip_train_and_save(&config, k_temp_path, &trained, &size) == SNE_OK,
          "load: the model is trained and saved");
    check(sne_roundtrip_load_and_evaluate(k_temp_path, &reloaded, &params) == SNE_OK,
          "load: the saved model loads and evaluates");
    check(params == SNE_ROUNDTRIP_EXPECTED_PARAMS && params == 17U,
          "load: the reloaded network owns seventeen parameters");
    check(reloaded.correct == trained.correct,
          "load: the correct count survives the round trip");
    check(reloaded.final_loss == trained.final_loss,
          "load: the loss survives bit for bit");

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        if (reloaded.outputs[i] != trained.outputs[i]) {
            identical = 0;
        }
    }

    check(identical, "load: every output survives bit for bit");
}

static void test_run(void)
{
    SneXorConfig config;
    SneRoundtripResult result;

    sne_xor_default_config(&config);

    check(sne_roundtrip_run(&config, k_temp_path, &result) == SNE_OK,
          "run: the full round trip completes");
    check(result.file_size == SNE_ROUNDTRIP_EXPECTED_SIZE,
          "run: the file size is reported");
    check(result.param_count == SNE_ROUNDTRIP_EXPECTED_PARAMS,
          "run: the parameter count is reported");
    check(result.outputs_match == 1, "run: the outputs match");
    check(result.correct_match == 1, "run: the correct counts match");
    check(result.loss_match == 1, "run: the losses match");
    check(result.trained.correct == SNE_XOR_SAMPLE_COUNT,
          "run: the trained network solves XOR");
    check(result.reloaded.correct == SNE_XOR_SAMPLE_COUNT,
          "run: the reloaded network solves XOR");
}

static void test_corrupt_buffer(void)
{
    SneXorConfig config;
    Network net;
    Network loaded;
    unsigned char *buffer = NULL;
    size_t offsets[8];
    size_t size = 0U;
    size_t written = 0U;
    size_t i = 0U;
    SneStatus status = SNE_OK;
    int all_rejected = 1;
    int all_zeroed = 1;

    sne_xor_default_config(&config);

    check(sne_xor_build_network(&config, &net) == SNE_OK,
          "corrupt: the network is built");
    check(sne_network_serialized_size(&net, &size) == SNE_OK &&
          size == SNE_ROUNDTRIP_EXPECTED_SIZE,
          "corrupt: the buffer size is known");

    buffer = (unsigned char *)sne_alloc(size, sizeof(unsigned char), &status);
    check(buffer != NULL && status == SNE_OK,
          "corrupt: the buffer is allocated");
    check(sne_network_serialize(&net, buffer, size, &written) == SNE_OK &&
          written == size,
          "corrupt: the network serializes");

    offsets[0] = 0U;
    offsets[1] = 4U;
    offsets[2] = 8U;
    offsets[3] = 12U;
    offsets[4] = 16U;
    offsets[5] = 20U;
    offsets[6] = 24U;
    offsets[7] = size - 1U;

    for (i = 0U; i < 8U; ++i) {
        loaded.num_layers = 0U;
        loaded.layers = NULL;

        if (sne_roundtrip_corrupt_buffer(buffer, size, offsets[i], &loaded) == SNE_OK) {
            all_rejected = 0;
        }

        if (loaded.num_layers != 0U || loaded.layers != NULL) {
            all_zeroed = 0;
        }

        sne_network_destroy(&loaded);
    }

    check(all_rejected, "corrupt: every flipped byte is rejected");
    check(all_zeroed, "corrupt: a rejected load leaves the network zeroed");

    loaded.num_layers = 0U;
    loaded.layers = NULL;
    check(sne_roundtrip_corrupt_buffer(buffer, size, size, &loaded) == SNE_ERR_OUT_OF_RANGE,
          "corrupt: an offset past the end is out of range");
    check(sne_roundtrip_corrupt_buffer(buffer, 0U, 0U, &loaded) == SNE_ERR_OUT_OF_RANGE,
          "corrupt: an empty buffer is out of range");
    check(sne_roundtrip_corrupt_buffer(NULL, size, 0U, &loaded) == SNE_ERR_NULL_PTR,
          "corrupt: a NULL buffer is rejected");
    check(sne_roundtrip_corrupt_buffer(buffer, size, 0U, NULL) == SNE_ERR_NULL_PTR,
          "corrupt: a NULL network is rejected");

    SNE_SAFE_FREE(buffer);
    sne_network_destroy(&net);
}

static void test_truncated(void)
{
    SneXorConfig config;
    Network net;
    Network loaded;
    unsigned char *buffer = NULL;
    size_t size = 0U;
    size_t written = 0U;
    SneStatus status = SNE_OK;

    sne_xor_default_config(&config);

    check(sne_xor_build_network(&config, &net) == SNE_OK,
          "truncated: the network is built");
    check(sne_network_serialized_size(&net, &size) == SNE_OK &&
          size == SNE_ROUNDTRIP_EXPECTED_SIZE,
          "truncated: the buffer size is known");

    buffer = (unsigned char *)sne_alloc(size, sizeof(unsigned char), &status);
    check(buffer != NULL && status == SNE_OK,
          "truncated: the buffer is allocated");
    check(sne_network_serialize(&net, buffer, size, &written) == SNE_OK &&
          written == size,
          "truncated: the network serializes");

    loaded.num_layers = 0U;
    loaded.layers = NULL;
    check(sne_network_deserialize(buffer, size - 1U, &loaded) != SNE_OK,
          "truncated: one byte short is rejected");
    check(loaded.num_layers == 0U && loaded.layers == NULL,
          "truncated: the rejected load leaves the network zeroed");
    sne_network_destroy(&loaded);

    SNE_SAFE_FREE(buffer);
    sne_network_destroy(&net);
}

static void test_corrupt_file(void)
{
    SneXorConfig config;
    SneXorResult trained;
    Network loaded;
    size_t size = 0U;

    sne_xor_default_config(&config);

    check(sne_roundtrip_train_and_save(&config, k_temp_path, &trained, &size) == SNE_OK,
          "corrupt file: the model is saved");

    loaded.num_layers = 0U;
    loaded.layers = NULL;
    check(sne_roundtrip_corrupt_file(k_temp_path, 24U, &loaded) != SNE_OK,
          "corrupt file: a flipped layer byte is rejected");
    check(loaded.num_layers == 0U && loaded.layers == NULL,
          "corrupt file: the rejected load leaves the network zeroed");
    sne_network_destroy(&loaded);

    loaded.num_layers = 0U;
    loaded.layers = NULL;
    check(sne_roundtrip_corrupt_file(k_temp_path, size, &loaded) == SNE_ERR_OUT_OF_RANGE,
          "corrupt file: an offset past the end is out of range");
    sne_network_destroy(&loaded);
}

static void test_demo(void)
{
    check(sne_roundtrip_demo_main() == 0,
          "demo: the exit review report exits zero");
    check(file_exists(sne_roundtrip_default_path()),
          "demo: the model is written to models/xor.sne");
}

int main(void)
{
    printf("=== Running Model Round Trip Unit Tests ===\n");
    test_default_path();
    test_arguments();
    test_train_and_save();
    test_load();
    test_run();
    test_corrupt_buffer();
    test_truncated();
    test_corrupt_file();
    test_demo();
    (void)remove(k_temp_path);
    printf("=== All Model Round Trip Tests PASSED (%d/%d) ===\n",
           tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
