#include "engineering/boolean_equivalence.h"
#include <stdio.h>

#define CHECK(condition)                                      \
    do {                                                      \
        if (!(condition)) {                                   \
            printf("FAIL: %s (line %d)\n",                    \
                   #condition, __LINE__);                      \
            ++failures;                                       \
        } else {                                               \
            ++passed;                                          \
        }                                                      \
    } while (0)

static int passed = 0;
static int failures = 0;

int main(void)
{
    SneBooleanLiteral xor_sop_literals[] = {
        SNE_BOOLEAN_LITERAL_NEGATED,
        SNE_BOOLEAN_LITERAL_POSITIVE,
        SNE_BOOLEAN_LITERAL_POSITIVE,
        SNE_BOOLEAN_LITERAL_NEGATED
    };

    SneBooleanLiteral xor_pos_literals[] = {
        SNE_BOOLEAN_LITERAL_POSITIVE,
        SNE_BOOLEAN_LITERAL_POSITIVE,
        SNE_BOOLEAN_LITERAL_NEGATED,
        SNE_BOOLEAN_LITERAL_NEGATED
    };

    SneBooleanLiteral and_literals[] = {
        SNE_BOOLEAN_LITERAL_POSITIVE,
        SNE_BOOLEAN_LITERAL_POSITIVE
    };

    SneBooleanLiteral or_literals[] = {
        SNE_BOOLEAN_LITERAL_NEGATED,
        SNE_BOOLEAN_LITERAL_POSITIVE,
        SNE_BOOLEAN_LITERAL_POSITIVE,
        SNE_BOOLEAN_LITERAL_NEGATED
    };

    SneBooleanExpression xor_sop = {
        SNE_BOOLEAN_SOP, 2U, 2U, xor_sop_literals
    };

    SneBooleanExpression xor_pos = {
        SNE_BOOLEAN_POS, 2U, 2U, xor_pos_literals
    };

    SneBooleanExpression and_expression = {
        SNE_BOOLEAN_SOP, 2U, 1U, and_literals
    };

    SneBooleanExpression or_expression = {
        SNE_BOOLEAN_SOP, 2U, 2U, or_literals
    };

    SneBooleanExpression different_inputs = {
        SNE_BOOLEAN_SOP, 1U, 0U, NULL
    };

    SneLogicLevel equivalent = SNE_LOGIC_LOW;
    SneStatus status;

    status = sne_boolean_expressions_are_equivalent(
        &xor_sop, &xor_pos, &equivalent
    );
    CHECK(status == SNE_OK);
    CHECK(equivalent == SNE_LOGIC_HIGH);

    status = sne_boolean_expressions_are_equivalent(
        &and_expression, &or_expression, &equivalent
    );
    CHECK(status == SNE_OK);
    CHECK(equivalent == SNE_LOGIC_LOW);

    status = sne_boolean_expressions_are_equivalent(
        &xor_sop, &different_inputs, &equivalent
    );
    CHECK(status == SNE_ERR_INVALID_ARG);

    status = sne_boolean_expressions_are_equivalent(
        NULL, &xor_pos, &equivalent
    );
    CHECK(status == SNE_ERR_NULL_PTR);

    status = sne_boolean_expressions_are_equivalent(
        &xor_sop, &xor_pos, NULL
    );
    CHECK(status == SNE_ERR_NULL_PTR);

    printf("\nBoolean Equivalence Tests: %d passed, %d failed\n",
           passed, failures);

    return (failures == 0) ? 0 : 1;
}