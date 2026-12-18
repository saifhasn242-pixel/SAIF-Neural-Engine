#include "ai/model_roundtrip.h"

#include <stdio.h>
#include <string.h>

#include "ai/serialize.h"
#include "core/sne_memory.h"

/*
 * Stage 5.7 - Gate 5 exit review.
 *
 * Every comparison here is exact on purpose: the writer stores each
 * parameter as its 64 raw bits, so a reload that changes one bit is a
 * defect and must not be hidden behind a tolerance.
 */

static const char k_roundtrip_path[] = SNE_ROUNDTRIP_DEFAULT_PATH;

const char *sne_roundtrip_default_path(void)
{
    return k_roundtrip_path;
}

SneStatus sne_roundtrip_train_and_save(
    const SneXorConfig *config,
    const char *path,
    SneXorResult *out_trained,
    size_t *out_file_size
)
{
    Network network;
    SneStatus status;
    size_t file_size = 0U;

    if (config == NULL || path == NULL || out_trained == NULL || out_file_size == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_xor_validate_config(config);
    if (status != SNE_OK) {
        return status;
    }

    network.num_layers = 0U;
    network.layers = NULL;

    status = sne_xor_build_network(config, &network);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_xor_train(config, &network, out_trained);

    if (status == SNE_OK) {
        status = sne_network_serialized_size(&network, &file_size);
    }

    if (status == SNE_OK) {
        status = sne_network_save(&network, path);
    }

    sne_network_destroy(&network);

    if (status != SNE_OK) {
        return status;
    }

    *out_file_size = file_size;

    return SNE_OK;
}

SneStatus sne_roundtrip_load_and_evaluate(
    const char *path,
    SneXorResult *out_reloaded,
    size_t *out_param_count
)
{
    Network network;
    SneStatus status;
    size_t i = 0U;

    if (path == NULL || out_reloaded == NULL || out_param_count == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    network.num_layers = 0U;
    network.layers = NULL;

    status = sne_network_load(path, &network);
    if (status != SNE_OK) {
        return status;
    }

    out_reloaded->initial_loss = 0.0;
    out_reloaded->final_loss = 0.0;
    out_reloaded->correct = 0U;
    out_reloaded->epochs_run = 0U;

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        out_reloaded->outputs[i] = 0.0;
    }

    status = sne_xor_evaluate(&network, out_reloaded);

    if (status == SNE_OK) {
        *out_param_count = sne_network_param_count(&network);
    }

    sne_network_destroy(&network);

    return status;
}

SneStatus sne_roundtrip_run(
    const SneXorConfig *config,
    const char *path,
    SneRoundtripResult *out_result
)
{
    SneStatus status;
    size_t i = 0U;

    if (config == NULL || path == NULL || out_result == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    out_result->file_size = 0U;
    out_result->param_count = 0U;
    out_result->outputs_match = 0;
    out_result->correct_match = 0;
    out_result->loss_match = 0;

    out_result->trained.initial_loss = 0.0;
    out_result->trained.final_loss = 0.0;
    out_result->trained.correct = 0U;
    out_result->trained.epochs_run = 0U;

    out_result->reloaded.initial_loss = 0.0;
    out_result->reloaded.final_loss = 0.0;
    out_result->reloaded.correct = 0U;
    out_result->reloaded.epochs_run = 0U;

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        out_result->trained.outputs[i] = 0.0;
        out_result->reloaded.outputs[i] = 0.0;
    }

    status = sne_roundtrip_train_and_save(
        config,
        path,
        &out_result->trained,
        &out_result->file_size
    );
    if (status != SNE_OK) {
        return status;
    }

    status = sne_roundtrip_load_and_evaluate(
        path,
        &out_result->reloaded,
        &out_result->param_count
    );
    if (status != SNE_OK) {
        return status;
    }

    out_result->outputs_match = 1;

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        if (out_result->trained.outputs[i] != out_result->reloaded.outputs[i]) {
            out_result->outputs_match = 0;
        }
    }

    out_result->correct_match =
        (out_result->trained.correct == out_result->reloaded.correct) ? 1 : 0;
    out_result->loss_match =
        (out_result->trained.final_loss == out_result->reloaded.final_loss) ? 1 : 0;

    return SNE_OK;
}

SneStatus sne_roundtrip_corrupt_buffer(
    const unsigned char *buffer,
    size_t buffer_size,
    size_t offset,
    Network *out_network
)
{
    unsigned char *copy = NULL;
    SneStatus status = SNE_OK;
    SneStatus result;

    if (buffer == NULL || out_network == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (buffer_size == 0U || offset >= buffer_size) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    out_network->num_layers = 0U;
    out_network->layers = NULL;

    copy = (unsigned char *)sne_alloc(buffer_size, sizeof(unsigned char), &status);
    if (copy == NULL || status != SNE_OK) {
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    memcpy(copy, buffer, buffer_size);
    copy[offset] = (unsigned char)(copy[offset] ^ 0x01u);

    result = sne_network_deserialize(copy, buffer_size, out_network);

    SNE_SAFE_FREE(copy);

    return result;
}

SneStatus sne_roundtrip_corrupt_file(
    const char *path,
    size_t offset,
    Network *out_network
)
{
    FILE *file = NULL;
    unsigned char *buffer = NULL;
    long length = 0L;
    size_t size = 0U;
    size_t read_count = 0U;
    SneStatus status = SNE_OK;
    SneStatus result;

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
        fclose(file);
        return SNE_ERR_FILE_IO;
    }

    length = ftell(file);
    if (length <= 0L) {
        fclose(file);
        return SNE_ERR_FILE_IO;
    }

    if (fseek(file, 0L, SEEK_SET) != 0) {
        fclose(file);
        return SNE_ERR_FILE_IO;
    }

    size = (size_t)length;

    buffer = (unsigned char *)sne_alloc(size, sizeof(unsigned char), &status);
    if (buffer == NULL || status != SNE_OK) {
        fclose(file);
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    read_count = fread(buffer, sizeof(unsigned char), size, file);
    fclose(file);

    if (read_count != size) {
        SNE_SAFE_FREE(buffer);
        return SNE_ERR_FILE_IO;
    }

    result = sne_roundtrip_corrupt_buffer(buffer, size, offset, out_network);

    SNE_SAFE_FREE(buffer);

    return result;
}

int sne_roundtrip_demo_main(void)
{
    SneXorConfig config;
    SneRoundtripResult result;
    SneStatus status;
    SneStatus corrupt_status;
    Network rejected;
    int ok = 1;

    sne_xor_default_config(&config);

    printf("=== SAIF Neural Engine - Gate 5 Exit Review ===\n");
    printf("stage        : 5.7 model round trip\n");
    printf("model file   : %s\n", sne_roundtrip_default_path());
    printf("architecture : 2 -> %u -> 1 (sigmoid, sigmoid)\n", (unsigned)config.hidden_size);
    printf("epochs       : %u\n", (unsigned)config.epochs);

    status = sne_roundtrip_run(&config, sne_roundtrip_default_path(), &result);
    if (status != SNE_OK) {
        printf("round trip failed with status %d\n", (int)status);
        return 1;
    }

    printf("parameters   : %u\n", (unsigned)result.param_count);
    printf("file size    : %u bytes\n", (unsigned)result.file_size);
    printf("trained loss : %.6e\n", result.trained.final_loss);
    printf("reloaded loss: %.6e\n", result.reloaded.final_loss);
    printf("outputs      : %s\n",
           (result.outputs_match != 0) ? "identical bit for bit" : "different");
    printf("correct      : %u / %u trained, %u / %u reloaded\n",
           (unsigned)result.trained.correct,
           (unsigned)SNE_XOR_SAMPLE_COUNT,
           (unsigned)result.reloaded.correct,
           (unsigned)SNE_XOR_SAMPLE_COUNT);

    rejected.num_layers = 0U;
    rejected.layers = NULL;

    corrupt_status = sne_roundtrip_corrupt_file(
        sne_roundtrip_default_path(),
        24U,
        &rejected
    );

    sne_network_destroy(&rejected);

    printf("corrupt file : %s (status %d)\n",
           (corrupt_status == SNE_OK) ? "accepted" : "rejected",
           (int)corrupt_status);

    if (result.outputs_match == 0 || result.correct_match == 0 || result.loss_match == 0) {
        ok = 0;
    }

    if (result.trained.correct != SNE_XOR_SAMPLE_COUNT) {
        ok = 0;
    }

    if (result.reloaded.correct != SNE_XOR_SAMPLE_COUNT) {
        ok = 0;
    }

    if (corrupt_status == SNE_OK) {
        ok = 0;
    }

    return (ok != 0) ? 0 : 1;
}
