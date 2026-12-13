#ifndef SNE_ENGINEERING_BOOLEAN_EQUIVALENCE_H
#define SNE_ENGINEERING_BOOLEAN_EQUIVALENCE_H

#include "engineering/boolean_expression.h"

/*
 * Compare two Boolean expressions for every possible input combination.
 *
 * SNE_LOGIC_HIGH: expressions are equivalent.
 * SNE_LOGIC_LOW:  expressions are not equivalent.
 */
SneStatus sne_boolean_expressions_are_equivalent(
    const SneBooleanExpression *expression_a,
    const SneBooleanExpression *expression_b,
    SneLogicLevel *out_equivalent
);

#endif /* SNE_ENGINEERING_BOOLEAN_EQUIVALENCE_H */