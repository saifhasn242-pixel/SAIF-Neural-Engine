#include "engineering/truth_table.h"
#include "core/sne_memory.h"
#include <stddef.h>

static SneStatus sne_truth_table_validate_level(SneLogicLevel level) {
    if (level != SNE_LOGIC_LOW && level != SNE_LOGIC_HIGH) {
        return SNE_ERR_INVALID_ARG;
    }
    return SNE_OK;
}

SneStatus sne_truth_table_generate(
    size_t num_inputs,
    SneLogicEvalFunc eval_func,
    void *user_data,
    SneTruthTable *out_table
) {
    size_t num_rows = 0U;
    SneLogicLevel *outputs = NULL;
    SneLogicLevel row_inputs[SNE_TRUTH_TABLE_MAX_INPUTS];
    SneStatus status = SNE_OK;

    if (eval_func == NULL || out_table == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (num_inputs == 0U || num_inputs > SNE_TRUTH_TABLE_MAX_INPUTS) {
        return SNE_ERR_INVALID_ARG;
    }

    num_rows = ((size_t)1U) << num_inputs;
    outputs = (SneLogicLevel *)sne_calloc(num_rows, sizeof(SneLogicLevel), &status);
    if (outputs == NULL) {
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    for (size_t row = 0U; row < num_rows; ++row) {
        SneLogicLevel out_val = SNE_LOGIC_LOW;

        for (size_t col = 0U; col < num_inputs; ++col) {
            size_t shift = num_inputs - 1U - col;
            row_inputs[col] = ((row >> shift) & (size_t)1U)
                              ? SNE_LOGIC_HIGH
                              : SNE_LOGIC_LOW;
        }

        status = eval_func(row_inputs, num_inputs, &out_val, user_data);
        if (status != SNE_OK) {
            SNE_SAFE_FREE(outputs);
            return status;
        }

        status = sne_truth_table_validate_level(out_val);
        if (status != SNE_OK) {
            SNE_SAFE_FREE(outputs);
            return status;
        }

        outputs[row] = out_val;
    }

    out_table->num_inputs = num_inputs;
    out_table->num_rows = num_rows;
    out_table->outputs = outputs;

    return SNE_OK;
}

void sne_truth_table_destroy(SneTruthTable *table) {
    if (table == NULL) {
        return;
    }

    SNE_SAFE_FREE(table->outputs);
    table->num_inputs = 0U;
    table->num_rows = 0U;
}

SneStatus sne_truth_table_get_input(
    const SneTruthTable *table,
    size_t row,
    size_t col,
    SneLogicLevel *out_level
) {
    size_t shift = 0U;

    if (table == NULL || out_level == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (table->outputs == NULL || table->num_inputs == 0U || table->num_rows == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (row >= table->num_rows || col >= table->num_inputs) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    shift = table->num_inputs - 1U - col;
    *out_level = ((row >> shift) & (size_t)1U)
                 ? SNE_LOGIC_HIGH
                 : SNE_LOGIC_LOW;

    return SNE_OK;
}

SneStatus sne_truth_table_get_output(
    const SneTruthTable *table,
    size_t row,
    SneLogicLevel *out_level
) {
    if (table == NULL || out_level == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (table->outputs == NULL || table->num_rows == 0U) {
        return SNE_ERR_INVALID_ARG;
    }

    if (row >= table->num_rows) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    *out_level = table->outputs[row];
    return SNE_OK;
}