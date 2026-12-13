#include "engineering/truth_table.h"
#include <stdio.h>
#include <stdlib.h>

static int tests_passed = 0;

static void check(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "[FAIL] %s\n", message);
        exit(EXIT_FAILURE);
    }
    printf("[PASS] %s\n", message);
    ++tests_passed;
}

/* Callback 1: 1-input NOT gate */
static SneStatus eval_not_gate(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
) {
    (void)user_data;
    if (num_inputs != 1U) {
        return SNE_ERR_INVALID_ARG;
    }
    return sne_logic_not(inputs[0], output);
}

/* Callback 2: 2-input XOR gate */
static SneStatus eval_xor_gate(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
) {
    (void)user_data;
    if (num_inputs != 2U) {
        return SNE_ERR_INVALID_ARG;
    }
    return sne_logic_xor(inputs[0], inputs[1], output);
}

/* Callback 3: 3-input Full Adder (select Sum or Carry via user_data) */
typedef enum {
    FA_OUT_SUM = 0,
    FA_OUT_CARRY = 1
} FullAdderOutputMode;

static SneStatus eval_full_adder(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
) {
    SneLogicLevel sum = SNE_LOGIC_LOW;
    SneLogicLevel cout = SNE_LOGIC_LOW;
    SneStatus status = SNE_OK;
    const FullAdderOutputMode *mode = (const FullAdderOutputMode *)user_data;

    if (num_inputs != 3U || mode == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    status = sne_logic_full_adder(inputs[0], inputs[1], inputs[2], &sum, &cout);
    if (status != SNE_OK) {
        return status;
    }

    *output = (*mode == FA_OUT_SUM) ? sum : cout;
    return SNE_OK;
}

/* Callback 4: Fails mid-way on row where both inputs are HIGH */
static SneStatus eval_fail_midway(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
) {
    (void)user_data;
    if (num_inputs != 2U) {
        return SNE_ERR_INVALID_ARG;
    }
    if (inputs[0] == SNE_LOGIC_HIGH && inputs[1] == SNE_LOGIC_HIGH) {
        return SNE_ERR_INVALID_ARG;
    }
    *output = SNE_LOGIC_LOW;
    return SNE_OK;
}

/* Callback 5: Produces an invalid logic level */
static SneStatus eval_invalid_output(
    const SneLogicLevel *inputs,
    size_t num_inputs,
    SneLogicLevel *output,
    void *user_data
) {
    (void)inputs;
    (void)num_inputs;
    (void)user_data;
    *output = (SneLogicLevel)99;
    return SNE_OK;
}

static void test_not_truth_table(void) {
    SneTruthTable table = {0};
    SneLogicLevel in0 = SNE_LOGIC_LOW;
    SneLogicLevel out = SNE_LOGIC_LOW;
    SneStatus status = sne_truth_table_generate(1U, eval_not_gate, NULL, &table);

    check(status == SNE_OK && table.num_inputs == 1U && table.num_rows == 2U,
          "NOT truth table: generates 2 rows");

    check(sne_truth_table_get_input(&table, 0U, 0U, &in0) == SNE_OK && in0 == SNE_LOGIC_LOW &&
          sne_truth_table_get_output(&table, 0U, &out) == SNE_OK && out == SNE_LOGIC_HIGH,
          "NOT truth table: row 0 (0 -> 1)");

    check(sne_truth_table_get_input(&table, 1U, 0U, &in0) == SNE_OK && in0 == SNE_LOGIC_HIGH &&
          sne_truth_table_get_output(&table, 1U, &out) == SNE_OK && out == SNE_LOGIC_LOW,
          "NOT truth table: row 1 (1 -> 0)");

    sne_truth_table_destroy(&table);
    check(table.outputs == NULL && table.num_inputs == 0U && table.num_rows == 0U,
          "NOT truth table: destroy resets fields");
}

static void test_xor_truth_table(void) {
    SneTruthTable table = {0};
    const SneLogicLevel expected[4] = {
        SNE_LOGIC_LOW, SNE_LOGIC_HIGH, SNE_LOGIC_HIGH, SNE_LOGIC_LOW
    };
    SneStatus status = sne_truth_table_generate(2U, eval_xor_gate, NULL, &table);
    int all_match = 1;

    check(status == SNE_OK && table.num_rows == 4U,
          "XOR truth table: generates 4 rows");
    
    for (size_t r = 0U; r < 4U; ++r) {
        SneLogicLevel a = SNE_LOGIC_LOW;
        SneLogicLevel b = SNE_LOGIC_LOW;
        SneLogicLevel out = SNE_LOGIC_LOW;
        if (sne_truth_table_get_input(&table, r, 0U, &a) != SNE_OK ||
            sne_truth_table_get_input(&table, r, 1U, &b) != SNE_OK ||
            sne_truth_table_get_output(&table, r, &out) != SNE_OK ||
            a != ((r >> 1U) & 1U ? SNE_LOGIC_HIGH : SNE_LOGIC_LOW) ||
            b != ((r & 1U) ? SNE_LOGIC_HIGH : SNE_LOGIC_LOW) ||
            out != expected[r]) {
            all_match = 0;
            break;
        }
    }

    check(all_match, "XOR truth table: all 4 rows match inputs and outputs");
    sne_truth_table_destroy(&table);
}

static void test_full_adder_truth_tables(void) {
    SneTruthTable sum_table = {0};
    SneTruthTable carry_table = {0};
    FullAdderOutputMode sum_mode = FA_OUT_SUM;
    FullAdderOutputMode carry_mode = FA_OUT_CARRY;

    const SneLogicLevel expected_sum[8] = {
        SNE_LOGIC_LOW, SNE_LOGIC_HIGH, SNE_LOGIC_HIGH, SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH, SNE_LOGIC_LOW, SNE_LOGIC_LOW, SNE_LOGIC_HIGH
    };
    const SneLogicLevel expected_carry[8] = {
        SNE_LOGIC_LOW, SNE_LOGIC_LOW, SNE_LOGIC_LOW, SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW, SNE_LOGIC_HIGH, SNE_LOGIC_HIGH, SNE_LOGIC_HIGH
    };

    int sum_ok = 1;
    int carry_ok = 1;

    check(sne_truth_table_generate(3U, eval_full_adder, &sum_mode, &sum_table) == SNE_OK,
          "Full Adder Sum truth table: generates 8 rows using user_data");
    check(sne_truth_table_generate(3U, eval_full_adder, &carry_mode, &carry_table) == SNE_OK,
          "Full Adder Carry truth table: generates 8 rows using user_data");

    for (size_t r = 0U; r < 8U; ++r) {
        SneLogicLevel s = SNE_LOGIC_LOW;
        SneLogicLevel c = SNE_LOGIC_LOW;
        if (sne_truth_table_get_output(&sum_table, r, &s) != SNE_OK || s != expected_sum[r]) {
            sum_ok = 0;
        }
        if (sne_truth_table_get_output(&carry_table, r, &c) != SNE_OK || c != expected_carry[r]) {
            carry_ok = 0;
        }
    }

    check(sum_ok, "Full Adder Sum truth table: all 8 rows match");
    check(carry_ok, "Full Adder Carry truth table: all 8 rows match");

    sne_truth_table_destroy(&sum_table);
    sne_truth_table_destroy(&carry_table);
}

static void test_error_and_boundary_cases(void) {
    SneTruthTable table = {0};
    SneLogicLevel level = SNE_LOGIC_HIGH;

    check(sne_truth_table_generate(2U, NULL, NULL, &table) == SNE_ERR_NULL_PTR,
          "Rejects NULL eval_func");
    check(sne_truth_table_generate(2U, eval_xor_gate, NULL, NULL) == SNE_ERR_NULL_PTR,
          "Rejects NULL out_table");
    check(sne_truth_table_generate(0U, eval_xor_gate, NULL, &table) == SNE_ERR_INVALID_ARG,
          "Rejects 0 inputs");
    check(sne_truth_table_generate(SNE_TRUTH_TABLE_MAX_INPUTS + 1U, eval_xor_gate, NULL, &table) == SNE_ERR_INVALID_ARG,
          "Rejects num_inputs above SNE_TRUTH_TABLE_MAX_INPUTS");

    check(sne_truth_table_generate(2U, eval_fail_midway, NULL, &table) == SNE_ERR_INVALID_ARG &&
          table.outputs == NULL,
          "Cleans up safely when callback fails mid-generation");
    check(sne_truth_table_generate(1U, eval_invalid_output, NULL, &table) == SNE_ERR_INVALID_ARG &&
          table.outputs == NULL,
          "Rejects invalid logic level returned by callback");

    check(sne_truth_table_generate(2U, eval_xor_gate, NULL, &table) == SNE_OK,
          "Valid table created for bounds testing");
    check(sne_truth_table_get_input(&table, 4U, 0U, &level) == SNE_ERR_OUT_OF_RANGE,
          "get_input rejects out-of-range row");
    check(sne_truth_table_get_input(&table, 0U, 2U, &level) == SNE_ERR_OUT_OF_RANGE,
          "get_input rejects out-of-range col");
    check(sne_truth_table_get_output(&table, 4U, &level) == SNE_ERR_OUT_OF_RANGE,
          "get_output rejects out-of-range row");
    check(sne_truth_table_get_output(&table, 0U, NULL) == SNE_ERR_NULL_PTR,
          "get_output rejects NULL output pointer");

    sne_truth_table_destroy(&table);
    sne_truth_table_destroy(&table);
    sne_truth_table_destroy(NULL);
    check(1, "Double destroy and destroy(NULL) are safe");
}

int main(void) {
    printf("=== Running Truth Table Unit Tests ===\n");
    test_not_truth_table();
    test_xor_truth_table();
    test_full_adder_truth_tables();
    test_error_and_boundary_cases();
    printf("=== All Truth Table Tests PASSED (%d/%d) ===\n", tests_passed, tests_passed);
    return EXIT_SUCCESS;
}