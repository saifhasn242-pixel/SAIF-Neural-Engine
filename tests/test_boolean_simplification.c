#include <stdio.h>

#include "engineering/boolean_simplification.h"
#include "engineering/boolean_expression.h"
#include "engineering/truth_table.h"
#include "core/sne_memory.h"

static unsigned int tests_passed = 0U;
static unsigned int tests_failed = 0U;

#define CHECK(condition)                                      \
    do {                                                      \
        if (condition) {                                      \
            ++tests_passed;                                   \
        } else {                                              \
            ++tests_failed;                                   \
            printf("FAIL: line %d: %s\n",                     \
                   __LINE__, #condition);                     \
        }                                                     \
    } while (0)

/* Functions used to generate two-input truth tables. */
typedef enum TestOperation {
    TEST_OPERATION_AND = 0,
    TEST_OPERATION_OR,
    TEST_OPERATION_XOR,
    TEST_OPERATION_LOW,
    TEST_OPERATION_HIGH
} TestOperation;

/*
 * Test function:
 * f(A, B, C) = A
 *
 * B and C do not affect the output.
 */
static SneStatus evaluate_first_input(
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

    if (num_inputs != 3U) {
        return SNE_ERR_INVALID_ARG;
    }

    *output = inputs[0];

    return SNE_OK;
}

/* Evaluate one of the two-input test functions. */
static SneStatus evaluate_two_input_function(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
)
{
    const TestOperation *operation =
        (const TestOperation *)user_data;

    if (inputs == NULL || output == NULL || operation == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (num_inputs != 2U) {
        return SNE_ERR_INVALID_ARG;
    }

    switch (*operation) {
        case TEST_OPERATION_AND:
            *output =
                (inputs[0] == SNE_LOGIC_HIGH &&
                 inputs[1] == SNE_LOGIC_HIGH)
                ? SNE_LOGIC_HIGH
                : SNE_LOGIC_LOW;
            break;

        case TEST_OPERATION_OR:
            *output =
                (inputs[0] == SNE_LOGIC_HIGH ||
                 inputs[1] == SNE_LOGIC_HIGH)
                ? SNE_LOGIC_HIGH
                : SNE_LOGIC_LOW;
            break;

        case TEST_OPERATION_XOR:
            *output =
                (inputs[0] != inputs[1])
                ? SNE_LOGIC_HIGH
                : SNE_LOGIC_LOW;
            break;

        case TEST_OPERATION_LOW:
            *output = SNE_LOGIC_LOW;
            break;

        case TEST_OPERATION_HIGH:
            *output = SNE_LOGIC_HIGH;
            break;

        default:
            return SNE_ERR_INVALID_ARG;
    }

    return SNE_OK;
}

/*
 * Verify that the simplified expression produces
 * exactly the same output as the original truth table
 * for every row.
 */
static void verify_simplified_expression(
    const SneTruthTable *table,
    const SneBooleanExpression *expression
)
{
    size_t row;
    size_t col;

    for (row = 0U; row < table->num_rows; ++row) {
        SneLogicLevel inputs[SNE_TRUTH_TABLE_MAX_INPUTS];
        SneLogicLevel original_output;
        SneLogicLevel simplified_output;
        SneStatus status;

        for (col = 0U; col < table->num_inputs; ++col) {
            status = sne_truth_table_get_input(
                table,
                row,
                col,
                &inputs[col]
            );

            CHECK(status == SNE_OK);

            if (status != SNE_OK) {
                break;
            }
        }

        if (col != table->num_inputs) {
            continue;
        }

        status = sne_truth_table_get_output(
            table,
            row,
            &original_output
        );

        CHECK(status == SNE_OK);

        if (status != SNE_OK) {
            continue;
        }

        status = sne_boolean_expression_evaluate(
            expression,
            inputs,
            &simplified_output
        );

        CHECK(status == SNE_OK);

        if (status == SNE_OK) {
            CHECK(simplified_output == original_output);
        }
    }
}

/* Original test: f(A, B, C) = A. */
static void test_sop_simplification(void)
{
    SneTruthTable table = {0};
    SneBooleanExpression simplified = {0};
    SneStatus status;

    status = sne_truth_table_generate(
        3U,
        evaluate_first_input,
        NULL,
        &table
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        return;
    }

    status = sne_boolean_simplify_sop(
        &table,
        &simplified
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_truth_table_destroy(&table);
        return;
    }

    CHECK(simplified.form == SNE_BOOLEAN_SOP);
    CHECK(simplified.num_inputs == 3U);
    CHECK(simplified.num_terms == 1U);
    CHECK(simplified.literals != NULL);

    if (simplified.literals != NULL &&
        simplified.num_terms == 1U &&
        simplified.num_inputs == 3U) {

        CHECK(
            simplified.literals[0] ==
            SNE_BOOLEAN_LITERAL_POSITIVE
        );

        CHECK(
            simplified.literals[1] ==
            SNE_BOOLEAN_LITERAL_DONT_CARE
        );

        CHECK(
            simplified.literals[2] ==
            SNE_BOOLEAN_LITERAL_DONT_CARE
        );
    }

    verify_simplified_expression(&table, &simplified);

    sne_boolean_expression_destroy(&simplified);
    sne_truth_table_destroy(&table);
}

/*
 * General test for two-input functions.
 * Checks the expected number of SOP terms and
 * verifies equivalence across every truth-table row.
 */
static void test_two_input_simplification(
    TestOperation operation,
    size_t expected_terms
)
{
    SneTruthTable table = {0};
    SneBooleanExpression simplified = {0};
    SneStatus status;

    status = sne_truth_table_generate(
        2U,
        evaluate_two_input_function,
        &operation,
        &table
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        return;
    }

    status = sne_boolean_simplify_sop(
        &table,
        &simplified
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_truth_table_destroy(&table);
        return;
    }

    CHECK(simplified.form == SNE_BOOLEAN_SOP);
    CHECK(simplified.num_inputs == 2U);
    CHECK(simplified.num_terms == expected_terms);

    if (expected_terms == 0U) {
        CHECK(simplified.literals == NULL);
    } else {
        CHECK(simplified.literals != NULL);
    }

    /* Constant HIGH should simplify to one all-DONT_CARE term. */
    if (operation == TEST_OPERATION_HIGH &&
        simplified.literals != NULL &&
        simplified.num_terms == 1U &&
        simplified.num_inputs == 2U) {

        CHECK(
            simplified.literals[0] ==
            SNE_BOOLEAN_LITERAL_DONT_CARE
        );

        CHECK(
            simplified.literals[1] ==
            SNE_BOOLEAN_LITERAL_DONT_CARE
        );
    }

    verify_simplified_expression(&table, &simplified);

    sne_boolean_expression_destroy(&simplified);
    sne_truth_table_destroy(&table);
}

static void test_invalid_arguments(void)
{
    SneBooleanExpression expression = {0};

    CHECK(
        sne_boolean_simplify_sop(NULL, &expression)
        == SNE_ERR_NULL_PTR
    );

    CHECK(
        sne_boolean_simplify_sop(NULL, NULL)
        == SNE_ERR_NULL_PTR
    );
}

/*
 * Fill an expression with a non-empty SOP so that
 * reuse of an already populated expression can be tested.
 */
static int build_non_empty_expression(
    SneBooleanExpression *expression
)
{
    SneTruthTable table = {0};
    TestOperation operation = TEST_OPERATION_AND;
    SneStatus status;

    status = sne_truth_table_generate(
        2U,
        evaluate_two_input_function,
        &operation,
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

/* Reusing a non-empty expression for a constant LOW result. */
static void test_reuse_expression_low(void)
{
    SneTruthTable table = {0};
    SneBooleanExpression expression = {0};
    TestOperation operation = TEST_OPERATION_LOW;
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    status = sne_truth_table_generate(
        2U,
        evaluate_two_input_function,
        &operation,
        &table
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    status = sne_boolean_simplify_sop(&table, &expression);

    CHECK(status == SNE_OK);
    CHECK(expression.form == SNE_BOOLEAN_SOP);
    CHECK(expression.num_inputs == 2U);
    CHECK(expression.num_terms == 0U);
    CHECK(expression.literals == NULL);

    verify_simplified_expression(&table, &expression);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);
}

/* Reusing a non-empty expression for a constant HIGH result. */
static void test_reuse_expression_high(void)
{
    SneTruthTable table = {0};
    SneBooleanExpression expression = {0};
    TestOperation operation = TEST_OPERATION_HIGH;
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    status = sne_truth_table_generate(
        2U,
        evaluate_two_input_function,
        &operation,
        &table
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    status = sne_boolean_simplify_sop(&table, &expression);

    CHECK(status == SNE_OK);
    CHECK(expression.form == SNE_BOOLEAN_SOP);
    CHECK(expression.num_inputs == 2U);
    CHECK(expression.num_terms == 1U);
    CHECK(expression.literals != NULL);

    if (expression.literals != NULL &&
        expression.num_terms == 1U &&
        expression.num_inputs == 2U) {

        CHECK(
            expression.literals[0] ==
            SNE_BOOLEAN_LITERAL_DONT_CARE
        );

        CHECK(
            expression.literals[1] ==
            SNE_BOOLEAN_LITERAL_DONT_CARE
        );
    }

    verify_simplified_expression(&table, &expression);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);
}

/* Reusing a non-empty expression for a general (non-constant) result. */
static void test_reuse_expression_general(void)
{
    SneTruthTable table = {0};
    SneBooleanExpression expression = {0};
    TestOperation operation = TEST_OPERATION_XOR;
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    status = sne_truth_table_generate(
        2U,
        evaluate_two_input_function,
        &operation,
        &table
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    status = sne_boolean_simplify_sop(&table, &expression);

    CHECK(status == SNE_OK);
    CHECK(expression.form == SNE_BOOLEAN_SOP);
    CHECK(expression.num_inputs == 2U);
    CHECK(expression.num_terms == 2U);
    CHECK(expression.literals != NULL);

    verify_simplified_expression(&table, &expression);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);
}

/* A failed simplification must leave the old expression untouched. */
static void test_failure_preserves_expression(void)
{
    SneTruthTable table = {0};
    SneBooleanExpression expression = {0};
    SneLogicLevel outputs[4] = {
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW
    };
    SneBooleanLiteral *saved_literals;
    SneBooleanLiteral saved_first;
    SneBooleanLiteral saved_second;
    size_t saved_terms;
    size_t saved_inputs;
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    saved_literals = expression.literals;
    saved_terms = expression.num_terms;
    saved_inputs = expression.num_inputs;

    if (saved_literals == NULL ||
        saved_terms != 1U ||
        saved_inputs != 2U) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    saved_first = saved_literals[0];
    saved_second = saved_literals[1];

    /* num_rows inconsistent with num_inputs. */
    table.num_inputs = 2U;
    table.num_rows = 3U;
    table.outputs = outputs;

    status = sne_boolean_simplify_sop(&table, &expression);

    CHECK(status == SNE_ERR_INVALID_ARG);
    CHECK(expression.literals == saved_literals);
    CHECK(expression.num_terms == saved_terms);
    CHECK(expression.num_inputs == saved_inputs);
    CHECK(expression.form == SNE_BOOLEAN_SOP);
    CHECK(expression.literals[0] == saved_first);
    CHECK(expression.literals[1] == saved_second);

    /* Invalid logic level with a consistent row count. */
    outputs[0] = (SneLogicLevel)7;
    table.num_rows = 4U;

    status = sne_boolean_simplify_sop(&table, &expression);

    CHECK(status == SNE_ERR_INVALID_ARG);
    CHECK(expression.literals == saved_literals);
    CHECK(expression.num_terms == saved_terms);
    CHECK(expression.num_inputs == saved_inputs);
    CHECK(expression.form == SNE_BOOLEAN_SOP);
    CHECK(expression.literals[0] == saved_first);
    CHECK(expression.literals[1] == saved_second);

    sne_boolean_expression_destroy(&expression);
}

#if defined(SNE_MEMORY_TRACK)

/*
 * Reusing a populated expression must not leave a live block behind.
 * The count is taken around the call, so the assertion is a number
 * produced by this build and not an expectation.
 */
static void test_reuse_leaves_no_live_block(void)
{
    SneTruthTable table = {0};
    SneBooleanExpression expression = {0};
    TestOperation operation = TEST_OPERATION_XOR;
    size_t before;
    size_t after;
    SneStatus status;

    CHECK(build_non_empty_expression(&expression) == 1);

    status = sne_truth_table_generate(
        2U,
        evaluate_two_input_function,
        &operation,
        &table
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        sne_boolean_expression_destroy(&expression);
        return;
    }

    before = sne_memory_live_blocks();

    status = sne_boolean_simplify_sop(&table, &expression);

    after = sne_memory_live_blocks();

    CHECK(status == SNE_OK);
    CHECK(after == before);

    printf("live blocks before reuse: %lu\n",
           (unsigned long)before);
    printf("live blocks after reuse:  %lu\n",
           (unsigned long)after);

    sne_boolean_expression_destroy(&expression);
    sne_truth_table_destroy(&table);

    printf("live blocks after destroy: %lu\n",
           (unsigned long)sne_memory_live_blocks());

    CHECK(sne_memory_live_blocks() == 0U);
}

/*
 * Sweep a forced failure across every allocation the call makes.
 * A failure masked by a later success would return SNE_OK here,
 * and the sweep would stop early with the expression replaced.
 */
static void test_allocation_failure_is_not_masked(void)
{
    SneTruthTable table = {0};
    TestOperation operation = TEST_OPERATION_XOR;
    size_t fail_index;
    size_t swept = 0U;
    SneStatus status;

    status = sne_truth_table_generate(
        2U,
        evaluate_two_input_function,
        &operation,
        &table
    );

    CHECK(status == SNE_OK);

    if (status != SNE_OK) {
        return;
    }

    for (fail_index = 1U; fail_index <= 64U; ++fail_index) {
        SneBooleanExpression expression = {0};
        SneBooleanLiteral *saved_literals;
        size_t saved_terms;

        if (build_non_empty_expression(&expression) != 1) {
            CHECK(0);
            break;
        }

        saved_literals = expression.literals;
        saved_terms = expression.num_terms;

        sne_memory_fail_at(fail_index);

        status = sne_boolean_simplify_sop(&table, &expression);

        sne_memory_fail_clear();

        if (status == SNE_OK) {
            /* Every allocation succeeded: the sweep is complete. */
            CHECK(expression.literals != NULL);
            sne_boolean_expression_destroy(&expression);
            break;
        }

        ++swept;

        CHECK(status == SNE_ERR_ALLOC_FAILED);
        CHECK(expression.literals == saved_literals);
        CHECK(expression.num_terms == saved_terms);

        sne_boolean_expression_destroy(&expression);
    }

    printf("allocation failures swept: %lu\n",
           (unsigned long)swept);

    CHECK(swept > 0U);

    sne_truth_table_destroy(&table);
}

#endif /* SNE_MEMORY_TRACK */

int main(void)
{
    printf("=== Boolean Simplification Tests ===\n");

    printf("\nTesting f(A,B,C) = A...\n");
    test_sop_simplification();

    printf("\nTesting AND...\n");
    test_two_input_simplification(
        TEST_OPERATION_AND,
        1U
    );

    printf("\nTesting OR...\n");
    test_two_input_simplification(
        TEST_OPERATION_OR,
        2U
    );

    printf("\nTesting XOR...\n");
    test_two_input_simplification(
        TEST_OPERATION_XOR,
        2U
    );

    printf("\nTesting constant LOW...\n");
    test_two_input_simplification(
        TEST_OPERATION_LOW,
        0U
    );

    printf("\nTesting constant HIGH...\n");
    test_two_input_simplification(
        TEST_OPERATION_HIGH,
        1U
    );

    printf("\nTesting invalid arguments...\n");
    test_invalid_arguments();

    printf("\nTesting reuse of a non-empty expression (LOW)...\n");
    test_reuse_expression_low();

    printf("\nTesting reuse of a non-empty expression (HIGH)...\n");
    test_reuse_expression_high();

    printf("\nTesting reuse of a non-empty expression (general)...\n");
    test_reuse_expression_general();

    printf("\nTesting failure preserves the old expression...\n");
    test_failure_preserves_expression();

#if defined(SNE_MEMORY_TRACK)
    printf("\nTesting reuse leaves no live block...\n");
    test_reuse_leaves_no_live_block();

    printf("\nTesting allocation failure is not masked...\n");
    test_allocation_failure_is_not_masked();
#endif

    printf("\nTests passed: %u\n", tests_passed);
    printf("Tests failed: %u\n", tests_failed);

    if (tests_failed != 0U) {
        printf("\nBoolean Simplification tests failed.\n");
        return 1;
    }

    printf("\nAll Boolean Simplification tests passed.\n");

    return 0;
}
