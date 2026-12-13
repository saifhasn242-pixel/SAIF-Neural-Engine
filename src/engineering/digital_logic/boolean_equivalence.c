#include "engineering/boolean_equivalence.h"
#include "core/sne_memory.h"

SneStatus sne_boolean_expressions_are_equivalent(
    const SneBooleanExpression *expression_a,
    const SneBooleanExpression *expression_b,
    SneLogicLevel *out_equivalent
)
{
    SneLogicLevel inputs[SNE_TRUTH_TABLE_MAX_INPUTS];
    size_t num_rows;
    size_t literal_count;
    SneStatus status;

    if (expression_a == NULL ||
        expression_b == NULL ||
        out_equivalent == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    *out_equivalent = SNE_LOGIC_LOW;

    if (expression_a->num_inputs == 0U ||
        expression_a->num_inputs > SNE_TRUTH_TABLE_MAX_INPUTS ||
        expression_b->num_inputs != expression_a->num_inputs) {
        return SNE_ERR_INVALID_ARG;
    }

    if (expression_a->num_terms > 0U &&
        expression_a->literals == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (expression_b->num_terms > 0U &&
        expression_b->literals == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_check_mul_overflow(
        expression_a->num_terms,
        expression_a->num_inputs,
        &literal_count
    );

    if (status != SNE_OK) {
        return status;
    }

    status = sne_check_mul_overflow(
        expression_b->num_terms,
        expression_b->num_inputs,
        &literal_count
    );

    if (status != SNE_OK) {
        return status;
    }

    num_rows = ((size_t)1U) << expression_a->num_inputs;

    for (size_t row = 0U; row < num_rows; ++row) {
        SneLogicLevel result_a;
        SneLogicLevel result_b;

        for (size_t col = 0U;
             col < expression_a->num_inputs;
             ++col) {
            size_t shift =
                expression_a->num_inputs - 1U - col;

            inputs[col] =
                ((row >> shift) & (size_t)1U)
                ? SNE_LOGIC_HIGH
                : SNE_LOGIC_LOW;
        }

        status = sne_boolean_expression_evaluate(
            expression_a,
            inputs,
            &result_a
        );

        if (status != SNE_OK) {
            return status;
        }

        status = sne_boolean_expression_evaluate(
            expression_b,
            inputs,
            &result_b
        );

        if (status != SNE_OK) {
            return status;
        }

        if (result_a != result_b) {
            *out_equivalent = SNE_LOGIC_LOW;
            return SNE_OK;
        }
    }

    *out_equivalent = SNE_LOGIC_HIGH;
    return SNE_OK;
}