#ifndef SNE_AI_MODEL_ROUNDTRIP_H
#define SNE_AI_MODEL_ROUNDTRIP_H

#include <stddef.h>
#include "ai/neural_network.h"
#include "ai/xor_demo.h"
#include "core/sne_core.h"

/*
 * Stage 5.7 - Gate 5 exit review.
 *
 * Closes the second and third Gate 5 exit criteria: a trained XOR network
 * is written to models/xor.sne, reloaded in a fresh Network and evaluated
 * again, and a damaged file is rejected without leaking memory.
 *
 * The module owns no global state. It trains through Stage 5.6, persists
 * through Stage 5.5 and compares the two evaluations field by field, so a
 * round trip that loses a single bit is reported as a mismatch instead of
 * being rounded away.
 */

#define SNE_ROUNDTRIP_DEFAULT_PATH "models/xor.sne"

#define SNE_ROUNDTRIP_EXPECTED_SIZE 176U
#define SNE_ROUNDTRIP_EXPECTED_PARAMS 17U

typedef struct {
    SneXorResult trained;
    SneXorResult reloaded;
    size_t file_size;
    size_t param_count;
    int outputs_match;
    int correct_match;
    int loss_match;
} SneRoundtripResult;

/* The documented model path, stable across calls. */
const char *sne_roundtrip_default_path(void);

/* Trains the XOR network, writes it to path and reports the file size. */
SneStatus sne_roundtrip_train_and_save(
    const SneXorConfig *config,
    const char *path,
    SneXorResult *out_trained,
    size_t *out_file_size
);

/* Loads path into a fresh Network, evaluates it and reports its parameter
 * count. The loaded Network is destroyed before returning. */
SneStatus sne_roundtrip_load_and_evaluate(
    const char *path,
    SneXorResult *out_reloaded,
    size_t *out_param_count
);

/* Trains, saves, reloads, evaluates and compares in one call. */
SneStatus sne_roundtrip_run(
    const SneXorConfig *config,
    const char *path,
    SneRoundtripResult *out_result
);

/* Flips the lowest bit of buffer[offset] in a private copy and deserializes
 * it. Returns the deserialization status, so SNE_OK means the damaged
 * buffer was accepted. out_network is zeroed first and stays zeroed when
 * the load is rejected. */
SneStatus sne_roundtrip_corrupt_buffer(
    const unsigned char *buffer,
    size_t buffer_size,
    size_t offset,
    Network *out_network
);

/* Reads path into memory and applies sne_roundtrip_corrupt_buffer to it. */
SneStatus sne_roundtrip_corrupt_file(
    const char *path,
    size_t offset,
    Network *out_network
);

/* Prints the exit review report. Returns 0 when every check passes. */
int sne_roundtrip_demo_main(void);

#endif /* SNE_AI_MODEL_ROUNDTRIP_H */
