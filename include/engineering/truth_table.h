#ifndef SNE_ENGINEERING_TRUTH_TABLE_H
#define SNE_ENGINEERING_TRUTH_TABLE_H

#include "core/sne_error.h"
#include "engineering/digital_logic.h"
#include <stddef.h>

/* Safe upper bound on input variables (2^16 = 65,536 rows) */
#define SNE_TRUTH_TABLE_MAX_INPUTS 16U

/* Callback signature for evaluating a logic function on a single input row */
typedef SneStatus (*SneLogicEvalFunc)(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
);

/* Truth table structure storing outputs for all 2^num_inputs combinations */
typedef struct SneTruthTable {
    size_t num_inputs;
    size_t num_rows;
    SneLogicLevel *outputs;
} SneTruthTable;

/* Generate a truth table for a logic function with 1..SNE_TRUTH_TABLE_MAX_INPUTS inputs */
SneStatus sne_truth_table_generate(
    size_t num_inputs,
    SneLogicEvalFunc eval_func,
    void *user_data,
    SneTruthTable *out_table
);

/* Release allocated memory and reset all fields safely */
void sne_truth_table_destroy(SneTruthTable *table);

/* Extract the logic level of input column col (0 = MSB) at row row */
SneStatus sne_truth_table_get_input(
    const SneTruthTable *table,
    size_t row,
    size_t col,
    SneLogicLevel *out_level
);

/* Read the stored output logic level at row row */
SneStatus sne_truth_table_get_output(
    const SneTruthTable *table,
    size_t row,
    SneLogicLevel *out_level
);

#endif /* SNE_ENGINEERING_TRUTH_TABLE_H */