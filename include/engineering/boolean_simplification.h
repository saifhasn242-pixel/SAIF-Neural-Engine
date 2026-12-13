#ifndef SNE_ENGINEERING_BOOLEAN_SIMPLIFICATION_H
#define SNE_ENGINEERING_BOOLEAN_SIMPLIFICATION_H

#include "engineering/boolean_expression.h"

/*
 * Simplify a truth table into an equivalent SOP expression
 * using Quine-McCluskey prime implicants.
 *
 * The output expression must be initialized to zero or be a
 * valid SneBooleanExpression previously created by SNE.
 */
SneStatus sne_boolean_simplify_sop(
    const SneTruthTable *table,
    SneBooleanExpression *out_expression
);

#endif /* SNE_ENGINEERING_BOOLEAN_SIMPLIFICATION_H */