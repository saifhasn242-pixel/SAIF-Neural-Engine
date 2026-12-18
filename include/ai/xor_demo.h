#ifndef SNE_AI_XOR_DEMO_H
#define SNE_AI_XOR_DEMO_H

#include <stddef.h>
#include <stdint.h>
#include "ai/neural_network.h"
#include "core/sne_core.h"

/*
 * Stage 5.6 - XOR training demonstration.
 *
 * A 2 -> hidden -> 1 sigmoid network trained with mean squared error and
 * online stochastic gradient descent on the four XOR samples. The sample
 * order is reshuffled every epoch by xorshift64*, seeded from the caller
 * seed, so a run is reproducible bit for bit.
 *
 * The demonstration owns no global state and allocates nothing itself:
 * the network is created, initialized, trained and destroyed through the
 * Stage 5.1 to 5.4 entry points.
 */

#define SNE_XOR_SAMPLE_COUNT 4U
#define SNE_XOR_INPUT_SIZE 2U
#define SNE_XOR_OUTPUT_SIZE 1U

#define SNE_XOR_DEFAULT_HIDDEN 4U
#define SNE_XOR_DEFAULT_EPOCHS 20000U
#define SNE_XOR_DEFAULT_LR 0.5
#define SNE_XOR_DEFAULT_SEED 1U

#define SNE_XOR_MAX_HIDDEN 64U
#define SNE_XOR_MAX_EPOCHS 1000000U

typedef struct {
    size_t hidden_size;
    size_t epochs;
    sne_real learning_rate;
    uint64_t seed;
} SneXorConfig;

typedef struct {
    sne_real initial_loss;
    sne_real final_loss;
    sne_real outputs[SNE_XOR_SAMPLE_COUNT];
    size_t correct;
    size_t epochs_run;
} SneXorResult;

/* Fills out_config with the documented defaults. NULL is ignored. */
void sne_xor_default_config(SneXorConfig *out_config);

/* Rejects NULL, a zero or oversized hidden size, a zero or oversized epoch
 * count, and a learning rate that is not finite and strictly positive. */
SneStatus sne_xor_validate_config(const SneXorConfig *config);

/* Flat row major 4 x 2 input table and the four targets. */
const sne_real *sne_xor_inputs(void);
const sne_real *sne_xor_targets(void);

/* One above one half, zero otherwise. */
int sne_xor_classify(sne_real value);

/* Creates the 2 -> hidden -> 1 network and applies He initialization. */
SneStatus sne_xor_build_network(const SneXorConfig *config, Network *out_network);

/* Runs the four samples and fills outputs, correct and final_loss. */
SneStatus sne_xor_evaluate(Network *network, SneXorResult *out_result);

/* Trains in place and fills the whole result. */
SneStatus sne_xor_train(
    const SneXorConfig *config,
    Network *network,
    SneXorResult *out_result
);

/* Builds, trains, evaluates and destroys in one call. */
SneStatus sne_xor_run(const SneXorConfig *config, SneXorResult *out_result);

/* Prints the demonstration report. Returns 0 when all four samples pass. */
int sne_xor_demo_main(void);

#endif /* SNE_AI_XOR_DEMO_H */
