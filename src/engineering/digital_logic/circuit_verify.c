#include "engineering/circuit_verify.h"

#include <stddef.h>
#include <stdint.h>

typedef struct SneCircuitVerifyContext {
    SneCircuitSim *sim;
    const size_t *input_ids;
    size_t output_id;
} SneCircuitVerifyContext;

static SneStatus sne_circuit_verify_bind(
    const SneCircuit *circuit,
    const size_t *input_ids,
    size_t num_inputs,
    size_t output_id
) {
    size_t i = 0U;
    size_t j = 0U;
    size_t input_nodes = 0U;

    if (circuit == NULL || input_ids == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (num_inputs == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (sne_circuit_get_node(circuit, output_id) == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i < num_inputs; ++i) {
        const SneCircuitNode *node = sne_circuit_get_node(circuit, input_ids[i]);

        if (node == NULL || node->type != SNE_CIRCUIT_NODE_INPUT) {
            return SNE_ERR_INVALID_ARG;
        }

        for (j = 0U; j < i; ++j) {
            if (input_ids[j] == input_ids[i]) {
                return SNE_ERR_INVALID_ARG;
            }
        }
    }

    for (i = 0U; i < circuit->num_slots; ++i) {
        const SneCircuitNode *node = circuit->nodes[i];

        if (node != NULL && node->type == SNE_CIRCUIT_NODE_INPUT) {
            ++input_nodes;
        }
    }

    if (input_nodes != num_inputs) {
        return SNE_ERR_INVALID_ARG;
    }

    return SNE_OK;
}

static SneStatus sne_circuit_verify_eval_row(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
) {
    const SneCircuitVerifyContext *ctx = (const SneCircuitVerifyContext *)user_data;
    uint8_t value = 0U;
    size_t i = 0U;
    SneStatus status = SNE_OK;

    if (inputs == NULL || output == NULL || ctx == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    for (i = 0U; i < num_inputs; ++i) {
        status = sne_circuit_sim_set_input(
            ctx->sim,
            ctx->input_ids[i],
            (uint8_t)(inputs[i] == SNE_LOGIC_HIGH ? 1U : 0U)
        );
        if (status != SNE_OK) {
            return status;
        }
    }

    status = sne_circuit_sim_evaluate(ctx->sim);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_circuit_sim_get_value(ctx->sim, ctx->output_id, &value);
    if (status != SNE_OK) {
        return status;
    }

    *output = (value != 0U) ? SNE_LOGIC_HIGH : SNE_LOGIC_LOW;
    return SNE_OK;
}

SneStatus sne_circuit_verify_structure(
    SneCircuit *circuit
) {
    SneCircuitSim sim = {0};
    SneStatus status = SNE_OK;

    if (circuit == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_circuit_sim_init(&sim, circuit);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_circuit_sim_evaluate(&sim);
    sne_circuit_sim_destroy(&sim);
    return status;
}

SneStatus sne_circuit_to_truth_table(
    SneCircuit *circuit,
    const size_t *input_ids,
    size_t num_inputs,
    size_t output_id,
    SneTruthTable *out_table
) {
    SneCircuitSim sim = {0};
    SneCircuitVerifyContext ctx;
    SneStatus status = SNE_OK;

    if (out_table == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_circuit_verify_bind(circuit, input_ids, num_inputs, output_id);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_circuit_sim_init(&sim, circuit);
    if (status != SNE_OK) {
        return status;
    }

    ctx.sim = &sim;
    ctx.input_ids = input_ids;
    ctx.output_id = output_id;

    status = sne_truth_table_generate(
        num_inputs,
        sne_circuit_verify_eval_row,
        &ctx,
        out_table
    );

    sne_circuit_sim_destroy(&sim);
    return status;
}

SneStatus sne_circuit_matches_truth_table(
    SneCircuit *circuit,
    const size_t *input_ids,
    size_t num_inputs,
    size_t output_id,
    const SneTruthTable *expected,
    int *out_match
) {
    SneTruthTable actual = {0};
    SneStatus status = SNE_OK;
    size_t row = 0U;
    int match = 1;

    if (expected == NULL || out_match == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    *out_match = 0;

    if (expected->outputs == NULL ||
        expected->num_rows == 0U ||
        expected->num_inputs != num_inputs) {
        return SNE_ERR_INVALID_ARG;
    }

    status = sne_circuit_to_truth_table(
        circuit,
        input_ids,
        num_inputs,
        output_id,
        &actual
    );
    if (status != SNE_OK) {
        return status;
    }

    if (actual.num_rows != expected->num_rows) {
        sne_truth_table_destroy(&actual);
        return SNE_ERR_INVALID_ARG;
    }

    for (row = 0U; row < actual.num_rows; ++row) {
        if (actual.outputs[row] != expected->outputs[row]) {
            match = 0;
            break;
        }
    }

    sne_truth_table_destroy(&actual);
    *out_match = match;
    return SNE_OK;
}
