#include "ai/xor_demo.h"

#include <math.h>
#include <stdio.h>

#include "ai/backprop.h"
#include "ai/forward.h"
#include "ai/init.h"
#include "ai/loss.h"

/*
 * Stage 5.6 - XOR training demonstration.
 *
 * The sample order is reshuffled every epoch by xorshift64*, a small
 * fully specified 64-bit generator, so the sequence of updates depends
 * only on the caller seed and not on the platform.
 */

#define SNE_XOR_GOLDEN 0x9E3779B97F4A7C15ULL
#define SNE_XOR_MULT 2685821657736338717ULL

static const sne_real k_xor_inputs[SNE_XOR_SAMPLE_COUNT][SNE_XOR_INPUT_SIZE] = {
    { 0.0, 0.0 },
    { 0.0, 1.0 },
    { 1.0, 0.0 },
    { 1.0, 1.0 }
};

static const sne_real k_xor_targets[SNE_XOR_SAMPLE_COUNT] = {
    0.0, 1.0, 1.0, 0.0
};

static uint64_t xor_next(uint64_t *state)
{
    uint64_t x = *state;

    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;

    return x * SNE_XOR_MULT;
}

static void xor_shuffle(size_t *order, size_t count, uint64_t *state)
{
    size_t i = 0U;

    for (i = 0U; i < count; ++i) {
        order[i] = i;
    }

    for (i = count - 1U; i > 0U; --i) {
        size_t j = (size_t)(xor_next(state) % (uint64_t)(i + 1U));
        size_t tmp = order[i];

        order[i] = order[j];
        order[j] = tmp;
    }
}

/*
 * Formats a 64-bit unsigned value in decimal without a printf length
 * modifier, because the Microsoft C runtime does not implement the
 * long long conversions that ISO C11 requires.
 */
static void xor_format_u64(uint64_t value, char *out_text, size_t out_size)
{
    char digits[21];
    size_t count = 0U;
    size_t i = 0U;

    if (out_text == NULL || out_size == 0U) {
        return;
    }

    if (value == 0U) {
        digits[count] = '0';
        count += 1U;
    }

    while (value > 0U && count < sizeof(digits)) {
        digits[count] = (char)('0' + (int)(value % 10U));
        value /= 10U;
        count += 1U;
    }

    if (count >= out_size) {
        count = out_size - 1U;
    }

    for (i = 0U; i < count; ++i) {
        out_text[i] = digits[count - 1U - i];
    }

    out_text[count] = '\0';
}

void sne_xor_default_config(SneXorConfig *out_config)
{
    if (out_config == NULL) {
        return;
    }

    out_config->hidden_size = SNE_XOR_DEFAULT_HIDDEN;
    out_config->epochs = SNE_XOR_DEFAULT_EPOCHS;
    out_config->learning_rate = SNE_XOR_DEFAULT_LR;
    out_config->seed = SNE_XOR_DEFAULT_SEED;
}

SneStatus sne_xor_validate_config(const SneXorConfig *config)
{
    if (config == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (config->hidden_size == 0U || config->hidden_size > SNE_XOR_MAX_HIDDEN) {
        return SNE_ERR_INVALID_ARG;
    }

    if (config->epochs == 0U || config->epochs > SNE_XOR_MAX_EPOCHS) {
        return SNE_ERR_INVALID_ARG;
    }

    if (!isfinite(config->learning_rate) || config->learning_rate <= 0.0) {
        return SNE_ERR_INVALID_ARG;
    }

    return SNE_OK;
}

const sne_real *sne_xor_inputs(void)
{
    return &k_xor_inputs[0][0];
}

const sne_real *sne_xor_targets(void)
{
    return &k_xor_targets[0];
}

int sne_xor_classify(sne_real value)
{
    return (value >= 0.5) ? 1 : 0;
}

SneStatus sne_xor_build_network(const SneXorConfig *config, Network *out_network)
{
    size_t layer_sizes[3];
    ActivationType acts[2];
    SneStatus status;

    if (out_network == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (config == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_xor_validate_config(config);
    if (status != SNE_OK) {
        return status;
    }

    layer_sizes[0] = SNE_XOR_INPUT_SIZE;
    layer_sizes[1] = config->hidden_size;
    layer_sizes[2] = SNE_XOR_OUTPUT_SIZE;

    acts[0] = ACT_SIGMOID;
    acts[1] = ACT_SIGMOID;

    status = sne_network_create(layer_sizes, acts, 2U, out_network);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_network_init_he(out_network, config->seed);
    if (status != SNE_OK) {
        sne_network_destroy(out_network);
        return status;
    }

    return SNE_OK;
}

SneStatus sne_xor_evaluate(Network *network, SneXorResult *out_result)
{
    size_t i = 0U;
    sne_real total = 0.0;
    SneStatus status;

    if (network == NULL || out_result == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_network_validate(network);
    if (status != SNE_OK) {
        return status;
    }

    out_result->correct = 0U;

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        const sne_real *values = NULL;
        size_t count = 0U;
        sne_real diff = 0.0;

        status = sne_network_forward(network, k_xor_inputs[i], SNE_XOR_INPUT_SIZE);
        if (status != SNE_OK) {
            return status;
        }

        status = sne_network_output(network, &values, &count);
        if (status != SNE_OK) {
            return status;
        }

        if (count != SNE_XOR_OUTPUT_SIZE) {
            return SNE_ERR_INVALID_ARG;
        }

        out_result->outputs[i] = values[0];

        if (sne_xor_classify(values[0]) == (int)k_xor_targets[i]) {
            out_result->correct += 1U;
        }

        diff = values[0] - k_xor_targets[i];
        total += diff * diff;
    }

    out_result->final_loss = total / (sne_real)SNE_XOR_SAMPLE_COUNT;

    return SNE_OK;
}

SneStatus sne_xor_train(
    const SneXorConfig *config,
    Network *network,
    SneXorResult *out_result
)
{
    size_t order[SNE_XOR_SAMPLE_COUNT];
    uint64_t state = 0U;
    size_t epoch = 0U;
    size_t i = 0U;
    SneStatus status;

    if (config == NULL || network == NULL || out_result == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_xor_validate_config(config);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_network_validate(network);
    if (status != SNE_OK) {
        return status;
    }

    out_result->initial_loss = 0.0;
    out_result->final_loss = 0.0;
    out_result->correct = 0U;
    out_result->epochs_run = 0U;

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        out_result->outputs[i] = 0.0;
    }

    status = sne_network_forward(network, k_xor_inputs[0], SNE_XOR_INPUT_SIZE);
    if (status != SNE_OK) {
        return status;
    }

    {
        const sne_real *values = NULL;
        size_t count = 0U;

        status = sne_network_output(network, &values, &count);
        if (status != SNE_OK) {
            return status;
        }

        if (count != SNE_XOR_OUTPUT_SIZE) {
            return SNE_ERR_INVALID_ARG;
        }

        status = sne_loss_value(
            LOSS_MSE,
            values,
            &k_xor_targets[0],
            SNE_XOR_OUTPUT_SIZE,
            &out_result->initial_loss
        );
        if (status != SNE_OK) {
            return status;
        }
    }

    state = config->seed;
    if (state == 0U) {
        state = SNE_XOR_GOLDEN;
    }

    for (epoch = 0U; epoch < config->epochs; ++epoch) {
        size_t k = 0U;

        xor_shuffle(order, SNE_XOR_SAMPLE_COUNT, &state);

        for (k = 0U; k < SNE_XOR_SAMPLE_COUNT; ++k) {
            size_t index = order[k];
            sne_real loss = 0.0;

            status = sne_network_train_step(
                network,
                k_xor_inputs[index],
                SNE_XOR_INPUT_SIZE,
                &k_xor_targets[index],
                SNE_XOR_OUTPUT_SIZE,
                LOSS_MSE,
                config->learning_rate,
                &loss
            );
            if (status != SNE_OK) {
                return status;
            }
        }
    }

    out_result->epochs_run = config->epochs;

    return sne_xor_evaluate(network, out_result);
}

SneStatus sne_xor_run(const SneXorConfig *config, SneXorResult *out_result)
{
    Network network;
    SneStatus status;

    if (config == NULL || out_result == NULL) {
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

    status = sne_xor_train(config, &network, out_result);

    sne_network_destroy(&network);

    return status;
}

int sne_xor_demo_main(void)
{
    SneXorConfig config;
    SneXorResult result;
    SneStatus status;
    char seed_text[24];
    size_t i = 0U;

    sne_xor_default_config(&config);

    xor_format_u64(config.seed, seed_text, sizeof(seed_text));

    printf("=== SAIF Neural Engine - XOR Training Demo ===\n");
    printf("architecture : 2 -> %u -> 1 (sigmoid, sigmoid)\n", (unsigned)config.hidden_size);
    printf("loss         : mean squared error\n");
    printf("optimizer    : online SGD, learning rate %.3f\n", config.learning_rate);
    printf("epochs       : %u\n", (unsigned)config.epochs);
    printf("seed         : %s\n", seed_text);

    status = sne_xor_run(&config, &result);
    if (status != SNE_OK) {
        printf("training failed with status %d\n", (int)status);
        return 1;
    }

    printf("initial loss : %.12f\n", result.initial_loss);
    printf("final loss   : %.6e\n", result.final_loss);
    printf("predictions  :\n");

    for (i = 0U; i < SNE_XOR_SAMPLE_COUNT; ++i) {
        const sne_real *row = &sne_xor_inputs()[i * SNE_XOR_INPUT_SIZE];
        int target = (int)sne_xor_targets()[i];
        int predicted = sne_xor_classify(result.outputs[i]);

        printf(
            "  %u %u -> %.6f  target %d  %s\n",
            (unsigned)row[0],
            (unsigned)row[1],
            result.outputs[i],
            target,
            (predicted == target) ? "ok" : "wrong"
        );
    }

    printf("correct      : %u / %u\n", (unsigned)result.correct, (unsigned)SNE_XOR_SAMPLE_COUNT);

    return (result.correct == SNE_XOR_SAMPLE_COUNT) ? 0 : 1;
}
