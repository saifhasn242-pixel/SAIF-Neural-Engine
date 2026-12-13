#include <stdio.h>
#include <stddef.h>

#include "engineering/digital_logic.h"

/* Test helper */
static int check_cond(int condition, const char *test_name)
{
    if (!condition) {
        printf("[FAIL] %s\n", test_name);
        return 1;
    }

    printf("[PASS] %s\n", test_name);
    return 0;
}

/* Binary gate function pointer */
typedef SneStatus (*BinaryGate)(
    SneLogicLevel,
    SneLogicLevel,
    SneLogicLevel *
);

/* Test all four input combinations of a binary gate */
static int test_binary_truth_table(
    BinaryGate gate,
    const SneLogicLevel expected[4],
    const char *name
) {
    SneLogicLevel result;
    SneLogicLevel a;
    SneLogicLevel b;
    int failures = 0;
    int index = 0;

    for (a = SNE_LOGIC_LOW; a <= SNE_LOGIC_HIGH; a++) {
        for (b = SNE_LOGIC_LOW; b <= SNE_LOGIC_HIGH; b++) {

            result = (SneLogicLevel)7;

            if (gate(a, b, &result) != SNE_OK ||
                result != expected[index]) {
                failures++;
            }

            index++;
        }
    }

    return check_cond(
        failures == 0,
        name
    );
}

/* Test invalid inputs and NULL result pointer */
static int test_binary_validation(
    BinaryGate gate,
    const char *name
) {
    SneLogicLevel result;
    int failures = 0;

    result = (SneLogicLevel)7;

    failures += check_cond(
        gate((SneLogicLevel)2, SNE_LOGIC_LOW, &result)
            == SNE_ERR_INVALID_ARG &&
        result == (SneLogicLevel)7,
        name
    );

    result = (SneLogicLevel)7;

    failures += check_cond(
        gate(SNE_LOGIC_LOW, (SneLogicLevel)2, &result)
            == SNE_ERR_INVALID_ARG &&
        result == (SneLogicLevel)7,
        name
    );

    failures += check_cond(
        gate(SNE_LOGIC_LOW, SNE_LOGIC_LOW, NULL)
            == SNE_ERR_NULL_PTR,
        name
    );

    return failures;
}

/* Test Half Adder truth table and error handling */
static int test_half_adder(void)
{
    /* Expected values for (A, B): 00, 01, 10, 11 */
    const SneLogicLevel expected_sum[4] = {
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW
    };

    const SneLogicLevel expected_carry[4] = {
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH
    };

    SneLogicLevel a;
    SneLogicLevel b;
    SneLogicLevel sum;
    SneLogicLevel carry;
    int truth_failures = 0;
    int failures = 0;
    int index = 0;

    for (a = SNE_LOGIC_LOW; a <= SNE_LOGIC_HIGH; a++) {
        for (b = SNE_LOGIC_LOW; b <= SNE_LOGIC_HIGH; b++) {

            sum = (SneLogicLevel)7;
            carry = (SneLogicLevel)7;

            if (sne_logic_half_adder(a, b, &sum, &carry) != SNE_OK ||
                sum != expected_sum[index] ||
                carry != expected_carry[index]) {
                truth_failures++;
            }

            index++;
        }
    }

    failures += check_cond(
        truth_failures == 0,
        "Half Adder: truth table (4 cases)"
    );

    sum = (SneLogicLevel)7;
    carry = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_half_adder(
            (SneLogicLevel)2, SNE_LOGIC_LOW, &sum, &carry
        ) == SNE_ERR_INVALID_ARG &&
        sum == (SneLogicLevel)7 &&
        carry == (SneLogicLevel)7,
        "Half Adder: rejects invalid A without modifying outputs"
    );

    sum = (SneLogicLevel)7;
    carry = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_half_adder(
            SNE_LOGIC_HIGH, (SneLogicLevel)2, &sum, &carry
        ) == SNE_ERR_INVALID_ARG &&
        sum == (SneLogicLevel)7 &&
        carry == (SneLogicLevel)7,
        "Half Adder: rejects invalid B without modifying outputs"
    );

    carry = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_half_adder(
            SNE_LOGIC_HIGH, SNE_LOGIC_HIGH, NULL, &carry
        ) == SNE_ERR_NULL_PTR &&
        carry == (SneLogicLevel)7,
        "Half Adder: rejects NULL sum pointer without modifying carry"
    );

    sum = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_half_adder(
            SNE_LOGIC_HIGH, SNE_LOGIC_LOW, &sum, NULL
        ) == SNE_ERR_NULL_PTR &&
        sum == (SneLogicLevel)7,
        "Half Adder: rejects NULL carry pointer without modifying sum"
    );

    failures += check_cond(
        sne_logic_half_adder(
            SNE_LOGIC_LOW, SNE_LOGIC_LOW, NULL, NULL
        ) == SNE_ERR_NULL_PTR,
        "Half Adder: rejects NULL sum and carry pointers"
    );

    return failures;
}

/* Test Full Adder truth table and error handling */
static int test_full_adder(void)
{
    /* Expected values for (A, B, Cin): 000 .. 111 */
    const SneLogicLevel expected_sum[8] = {
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH
    };

    const SneLogicLevel expected_cout[8] = {
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH
    };

    SneLogicLevel a;
    SneLogicLevel b;
    SneLogicLevel cin;
    SneLogicLevel sum;
    SneLogicLevel cout;
    int truth_failures = 0;
    int failures = 0;
    int index = 0;

    for (a = SNE_LOGIC_LOW; a <= SNE_LOGIC_HIGH; a++) {
        for (b = SNE_LOGIC_LOW; b <= SNE_LOGIC_HIGH; b++) {
            for (cin = SNE_LOGIC_LOW; cin <= SNE_LOGIC_HIGH; cin++) {

                sum = (SneLogicLevel)7;
                cout = (SneLogicLevel)7;

                if (sne_logic_full_adder(a, b, cin, &sum, &cout) != SNE_OK ||
                    sum != expected_sum[index] ||
                    cout != expected_cout[index]) {
                    truth_failures++;
                }

                index++;
            }
        }
    }

    failures += check_cond(
        truth_failures == 0,
        "Full Adder: truth table (8 cases)"
    );

    sum = (SneLogicLevel)7;
    cout = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_full_adder(
            (SneLogicLevel)2, SNE_LOGIC_LOW, SNE_LOGIC_LOW, &sum, &cout
        ) == SNE_ERR_INVALID_ARG &&
        sum == (SneLogicLevel)7 &&
        cout == (SneLogicLevel)7,
        "Full Adder: rejects invalid A without modifying outputs"
    );

    sum = (SneLogicLevel)7;
    cout = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_full_adder(
            SNE_LOGIC_HIGH, (SneLogicLevel)2, SNE_LOGIC_LOW, &sum, &cout
        ) == SNE_ERR_INVALID_ARG &&
        sum == (SneLogicLevel)7 &&
        cout == (SneLogicLevel)7,
        "Full Adder: rejects invalid B without modifying outputs"
    );

    sum = (SneLogicLevel)7;
    cout = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_full_adder(
            SNE_LOGIC_HIGH, SNE_LOGIC_LOW, (SneLogicLevel)2, &sum, &cout
        ) == SNE_ERR_INVALID_ARG &&
        sum == (SneLogicLevel)7 &&
        cout == (SneLogicLevel)7,
        "Full Adder: rejects invalid Cin without modifying outputs"
    );

    cout = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_full_adder(
            SNE_LOGIC_HIGH, SNE_LOGIC_HIGH, SNE_LOGIC_HIGH, NULL, &cout
        ) == SNE_ERR_NULL_PTR &&
        cout == (SneLogicLevel)7,
        "Full Adder: rejects NULL sum pointer without modifying cout"
    );

    sum = (SneLogicLevel)7;
    failures += check_cond(
        sne_logic_full_adder(
            SNE_LOGIC_HIGH, SNE_LOGIC_LOW, SNE_LOGIC_LOW, &sum, NULL
        ) == SNE_ERR_NULL_PTR &&
        sum == (SneLogicLevel)7,
        "Full Adder: rejects NULL cout pointer without modifying sum"
    );

    failures += check_cond(
        sne_logic_full_adder(
            SNE_LOGIC_LOW, SNE_LOGIC_LOW, SNE_LOGIC_LOW, NULL, NULL
        ) == SNE_ERR_NULL_PTR,
        "Full Adder: rejects NULL sum and cout pointers"
    );

    return failures;
}

int main(void)
{
    int failures = 0;

    /* Truth table expected values: 00, 01, 10, 11 */

    const SneLogicLevel and_expected[4] = {
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH
    };

    const SneLogicLevel or_expected[4] = {
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH
    };

    const SneLogicLevel nand_expected[4] = {
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW
    };

    const SneLogicLevel nor_expected[4] = {
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW
    };

    const SneLogicLevel xor_expected[4] = {
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW
    };

    const SneLogicLevel xnor_expected[4] = {
        SNE_LOGIC_HIGH,
        SNE_LOGIC_LOW,
        SNE_LOGIC_LOW,
        SNE_LOGIC_HIGH
    };

    printf("=== Running Digital Logic Unit Tests ===\n");

    /* 1. Binary logic gates */

    failures += test_binary_truth_table(
        sne_logic_and, and_expected,
        "AND: truth table"
    );

    failures += test_binary_truth_table(
        sne_logic_or, or_expected,
        "OR: truth table"
    );

    failures += test_binary_truth_table(
        sne_logic_nand, nand_expected,
        "NAND: truth table"
    );

    failures += test_binary_truth_table(
        sne_logic_nor, nor_expected,
        "NOR: truth table"
    );

    failures += test_binary_truth_table(
        sne_logic_xor, xor_expected,
        "XOR: truth table"
    );

    failures += test_binary_truth_table(
        sne_logic_xnor, xnor_expected,
        "XNOR: truth table"
    );

    /* 2. Binary gate validation */

    failures += test_binary_validation(
        sne_logic_and, "AND: input validation"
    );

    failures += test_binary_validation(
        sne_logic_or, "OR: input validation"
    );

    failures += test_binary_validation(
        sne_logic_nand, "NAND: input validation"
    );

    failures += test_binary_validation(
        sne_logic_nor, "NOR: input validation"
    );

    failures += test_binary_validation(
        sne_logic_xor, "XOR: input validation"
    );

    failures += test_binary_validation(
        sne_logic_xnor, "XNOR: input validation"
    );

    /* 3. NOT gate */

    {
        SneLogicLevel result = (SneLogicLevel)7;

        failures += check_cond(
            sne_logic_not(SNE_LOGIC_LOW, &result) == SNE_OK &&
            result == SNE_LOGIC_HIGH,
            "NOT: LOW becomes HIGH"
        );

        failures += check_cond(
            sne_logic_not(SNE_LOGIC_HIGH, &result) == SNE_OK &&
            result == SNE_LOGIC_LOW,
            "NOT: HIGH becomes LOW"
        );

        result = (SneLogicLevel)7;

        failures += check_cond(
            sne_logic_not((SneLogicLevel)2, &result)
                == SNE_ERR_INVALID_ARG &&
            result == (SneLogicLevel)7,
            "NOT: rejects invalid input without changing result"
        );

        failures += check_cond(
            sne_logic_not(SNE_LOGIC_LOW, NULL)
                == SNE_ERR_NULL_PTR,
            "NOT: rejects NULL result pointer"
        );
    }

    /* 4. Half Adder */

    failures += test_half_adder();

    /* 5. Full Adder */

    failures += test_full_adder();

    /* 6. Final result */

    if (failures == 0) {
        printf(
            "=== All Digital Logic Tests PASSED ===\n"
        );
        return 0;
    }

    printf(
        "=== Digital Logic Tests FAILED (%d failures) ===\n",
        failures
    );

    return 1;
}
