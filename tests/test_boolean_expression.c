#include "engineering/boolean_expression.h"
#include "engineering/digital_logic.h"

#include <stdio.h>

static unsigned int tests_run = 0U;
static unsigned int tests_passed = 0U;

#define CHECK(condition)                                      \
    do {                                                      \
        ++tests_run;                                           \
        if (condition) {                                       \
            ++tests_passed;                                    \
        } else {                                                \
            printf("FAIL: %s (line %d)\n",                    \
                   #condition,__LINE__);                       \
        }                                                       \
    } while (0)

static SneStatus xor_callback(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
)
{
    (void)user_data;

    if (inputs == NULL || output == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (num_inputs != 2U) {
        return SNE_ERR_INVALID_ARG;
    }

    return sne_logic_xor(inputs[0], inputs[1], output);
}

static SneStatus constant_callback(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
)
{
    SneLogicLevel value;

    (void)inputs;
    (void)num_inputs;

    if (output == NULL || user_data == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    value = *(const SneLogicLevel *)user_data;
    *output = value;

    return SNE_OK;
}

static void test_xor_expressions(void)
{
    SneTruthTable table = {0U, 0U, NULL};
    SneBooleanExpression sop = {
        SNE_BOOLEAN_SOP, 0U, 0U, NULL
    };
    SneBooleanExpression pos = {
        SNE_BOOLEAN_POS, 0U, 0U, NULL
    };

    SneLogicLevel inputs[2];
    SneLogicLevel result;
    SneStatus status;
    size_t row;

    status = sne_truth_table_generate(
        2U,
        xor_callback,
        NULL,
        &table
    );
    CHECK(status == SNE_OK);

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_SOP,
        &sop
    );
    CHECK(status == SNE_OK);
    CHECK(sop.num_terms == 2U);
    CHECK(sop.num_inputs == 2U);

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_POS,
        &pos
    );
    CHECK(status == SNE_OK);
    CHECK(pos.num_terms == 2U);
    CHECK(pos.num_inputs == 2U);

    for (row = 0U; row < table.num_rows; ++row) {
        SneLogicLevel expected;

        CHECK(
            sne_truth_table_get_input(
                &table, row, 0U, &inputs[0]
            ) == SNE_OK
        );

        CHECK(
            sne_truth_table_get_input(
                &table, row, 1U, &inputs[1]
            ) == SNE_OK
        );

        CHECK(
            sne_truth_table_get_output(
                &table, row, &expected
            ) == SNE_OK
        );

        status = sne_boolean_expression_evaluate(
            &sop,
            inputs,
            &result
        );
        CHECK(status == SNE_OK);
        CHECK(result == expected);

        status = sne_boolean_expression_evaluate(
            &pos,
            inputs,
            &result
        );
        CHECK(status == SNE_OK);
        CHECK(result == expected);
    }

    sne_boolean_expression_destroy(&sop);
    sne_boolean_expression_destroy(&pos);
    sne_truth_table_destroy(&table);

    CHECK(sop.literals == NULL);
    CHECK(pos.literals == NULL);
    CHECK(table.outputs == NULL);
}

static void test_constant_expressions(void)
{
    SneTruthTable table = {0U, 0U, NULL};
    SneBooleanExpression expression = {
        SNE_BOOLEAN_SOP, 0U, 0U, NULL
    };

    SneLogicLevel constant;
    SneLogicLevel input = SNE_LOGIC_LOW;
    SneLogicLevel result;
    SneStatus status;

    constant = SNE_LOGIC_LOW;

    status = sne_truth_table_generate(
        1U,
        constant_callback,
        &constant,
        &table
    );
    CHECK(status == SNE_OK);
    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_SOP,
        &expression
    );
    CHECK(status == SNE_OK);
    CHECK(expression.num_terms == 0U);

    status = sne_boolean_expression_evaluate(
        &expression,
        &input,
        &result
    );
    CHECK(status == SNE_OK);
    CHECK(result == SNE_LOGIC_LOW);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);

    constant = SNE_LOGIC_HIGH;

    status = sne_truth_table_generate(
        1U,
        constant_callback,
        &constant,
        &table
    );
    CHECK(status == SNE_OK);

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_POS,
        &expression
    );
    CHECK(status == SNE_OK);
    CHECK(expression.num_terms == 0U);

    status = sne_boolean_expression_evaluate(
        &expression,
        &input,
        &result
    );
    CHECK(status == SNE_OK);
    CHECK(result == SNE_LOGIC_HIGH);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);
}

static void test_invalid_arguments(void)
{
    SneTruthTable table = {0U, 0U, NULL};
    SneBooleanExpression expression = {
        SNE_BOOLEAN_SOP, 0U, 0U, NULL
    };

    SneLogicLevel input = SNE_LOGIC_LOW;
    SneLogicLevel result;
    SneStatus status;

    status = sne_boolean_expression_generate(
        NULL,
        SNE_BOOLEAN_SOP,
        &expression
    );
    CHECK(status == SNE_ERR_NULL_PTR);

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_SOP,
        NULL
    );
    CHECK(status == SNE_ERR_NULL_PTR);

    status = sne_boolean_expression_generate(
        &table,
        (SneBooleanForm)99,
        &expression
    );
    CHECK(status == SNE_ERR_INVALID_ARG);

    status = sne_boolean_expression_evaluate(
        NULL,
        &input,
        &result
    );
    CHECK(status == SNE_ERR_NULL_PTR);

    status = sne_boolean_expression_evaluate(
        &expression,
        NULL,
        &result
    );
    CHECK(status == SNE_ERR_NULL_PTR);

    status = sne_boolean_expression_evaluate(
        &expression,
        &input,
        NULL
    );
    CHECK(status == SNE_ERR_NULL_PTR);

    sne_boolean_expression_destroy(NULL);
}

/*
 * Build a non-empty SOP expression so that reuse of an
 * already populated expression can be tested.
 */
static int build_non_empty_expression(
    SneBooleanExpression *expression
)
{
    SneTruthTable table = {0U, 0U, NULL};
    SneStatus status;

    status = sne_truth_table_generate(
        2U,
        xor_callback,
        NULL,
        &table
    );

    if (status != SNE_OK) {
        return 0;
    }

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_SOP,
        expression
    );

    sne_truth_table_destroy(&table);

    if (status != SNE_OK) {
        return 0;
    }

    if (expression->literals == NULL ||
        expression->num_terms == 0U) {
        return 0;
    }

    return 1;
}

/* Reusing a non-empty expression for a SOP result. */
static void test_reuse_expression_sop(void)
{
    SneTruthTable table = {0U, 0U, NULL};
    SneBooleanExpression expression = {0};
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    status = sne_truth_table_generate(
        2U,
        xor_callback,
        NULL,
        &table
    );
    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_SOP,
        &expression
    );

    CHECK(status == SNE_OK);
    CHECK(expression.form == SNE_BOOLEAN_SOP);
    CHECK(expression.num_inputs == 2U);
    CHECK(expression.num_terms == 2U);
    CHECK(expression.literals != NULL);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);
}

/* Reusing a non-empty expression for a POS result. */
static void test_reuse_expression_pos(void)
{
    SneTruthTable table = {0U, 0U, NULL};
    SneBooleanExpression expression = {0};
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    status = sne_truth_table_generate(
        2U,
        xor_callback,
        NULL,
        &table
    );
    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_POS,
        &expression
    );

    CHECK(status == SNE_OK);
    CHECK(expression.form == SNE_BOOLEAN_POS);
    CHECK(expression.num_inputs == 2U);
    CHECK(expression.num_terms == 2U);
    CHECK(expression.literals != NULL);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);
}

/* Reusing a non-empty expression for a constant function. */
static void test_reuse_expression_constant(void)
{
    SneTruthTable table = {0U, 0U, NULL};
    SneBooleanExpression expression = {0};
    SneLogicLevel constant = SNE_LOGIC_LOW;
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    status = sne_truth_table_generate(
        1U,
        constant_callback,
        &constant,
        &table
    );
    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_SOP,
        &expression
    );

    CHECK(status == SNE_OK);
    CHECK(expression.form == SNE_BOOLEAN_SOP);
    CHECK(expression.num_inputs == 1U);
    CHECK(expression.num_terms == 0U);
    CHECK(expression.literals == NULL);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);
}

/* A failed generation must leave the old expression untouched. */
static void test_failure_preserves_expression(void)
{
    SneTruthTable table = {0U, 0U, NULL};
    SneBooleanExpression expression = {0};
    SneBooleanLiteral *saved_literals;
    SneBooleanLiteral saved[4];
    SneBooleanForm saved_form;
    size_t saved_terms;
    size_t saved_inputs;
    size_t i;
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    saved_literals = expression.literals;
    saved_terms = expression.num_terms;
    saved_inputs = expression.num_inputs;
    saved_form = expression.form;

    if (saved_literals == NULL ||
        saved_terms != 2U ||
        saved_inputs != 2U) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    for (i = 0U; i < 4U; ++i) {
        saved[i] = saved_literals[i];
    }

    /* Invalid table: outputs is NULL. */
    table.num_inputs = 2U;
    table.num_rows = 4U;
    table.outputs = NULL;

    status = sne_boolean_expression_generate(
        &table,
        SNE_BOOLEAN_SOP,
        &expression
    );

    CHECK(status == SNE_ERR_INVALID_ARG);
    CHECK(expression.literals == saved_literals);
    CHECK(expression.num_terms == saved_terms);
    CHECK(expression.num_inputs == saved_inputs);
    CHECK(expression.form == saved_form);

    for (i = 0U; i < 4U; ++i) {
        CHECK(expression.literals[i] == saved[i]);
    }

    /* Invalid form. */
    status = sne_boolean_expression_generate(
        &table,
        (SneBooleanForm)99,
        &expression
    );

    CHECK(status == SNE_ERR_INVALID_ARG);
    CHECK(expression.literals == saved_literals);
    CHECK(expression.num_terms == saved_terms);
    CHECK(expression.num_inputs == saved_inputs);
    CHECK(expression.form == saved_form);

    for (i = 0U; i < 4U; ++i) {
        CHECK(expression.literals[i] == saved[i]);
    }

    sne_boolean_expression_destroy(&expression);
}

int main(void)
{
    printf("=== Boolean Expression Tests ===\n");

    test_xor_expressions();
    test_constant_expressions();
    test_invalid_arguments();
    test_reuse_expression_sop();
    test_reuse_expression_pos();
    test_reuse_expression_constant();
    test_failure_preserves_expression();

    printf(
        "\n=== Boolean Expression Tests: %u/%u PASSED ===\n",
        tests_passed,
        tests_run
    );

    return (tests_passed == tests_run) ? 0 : 1;
    
}