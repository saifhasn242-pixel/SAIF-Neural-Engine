#ifndef SNE_ENGINEERING_BOOLEAN_EXPRESSION_H
#define SNE_ENGINEERING_BOOLEAN_EXPRESSION_H

#include "core/sne_error.h"
#include "engineering/truth_table.h"
#include <stddef.h>

typedef enum SneBooleanForm {
    SNE_BOOLEAN_SOP = 0,
    SNE_BOOLEAN_POS
} SneBooleanForm;

typedef enum SneBooleanLiteral {
    SNE_BOOLEAN_LITERAL_NEGATED = 0,
    SNE_BOOLEAN_LITERAL_POSITIVE = 1,
    SNE_BOOLEAN_LITERAL_DONT_CARE = 2
} SneBooleanLiteral;
/*
 * Each term contains num_inputs literals.
 * SOP: AND terms, then OR them.
 * POS: OR clauses, then AND them.
 */
typedef struct SneBooleanExpression {
    SneBooleanForm form;
    size_t num_inputs;
    size_t num_terms;
    SneBooleanLiteral *literals;
} SneBooleanExpression;

/*
 * Generate canonical SOP or POS from a truth table.
 *
 * The output expression must be initialized to zero or be a
 * valid SneBooleanExpression previously created by SNE.
 */
SneStatus sne_boolean_expression_generate(
    const SneTruthTable *table,
    SneBooleanForm form,
    SneBooleanExpression *out_expression
);

/* Evaluate the expression for one input combination. */
SneStatus sne_boolean_expression_evaluate(
    const SneBooleanExpression *expression,
    const SneLogicLevel *inputs,
    SneLogicLevel *out_result
);

/* Free expression memory and reset its fields. */
void sne_boolean_expression_destroy(
    SneBooleanExpression *expression
);

#endif /* SNE_ENGINEERING_BOOLEAN_EXPRESSION_H */