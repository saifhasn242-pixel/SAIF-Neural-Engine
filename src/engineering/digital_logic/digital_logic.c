#include "engineering/digital_logic.h"
#include <stddef.h>

/* Validate two logic inputs and the output pointer */
static SneStatus sne_logic_validate_binary(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *result
) {
    if (result == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if ((a != SNE_LOGIC_LOW && a != SNE_LOGIC_HIGH) ||
        (b != SNE_LOGIC_LOW && b != SNE_LOGIC_HIGH)) {
        return SNE_ERR_INVALID_ARG;
    }

    return SNE_OK;
}

/* Validate one logic input and the output pointer */
static SneStatus sne_logic_validate_unary(
    SneLogicLevel a,
    SneLogicLevel *result
) {
    if (result == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (a != SNE_LOGIC_LOW && a != SNE_LOGIC_HIGH) {
        return SNE_ERR_INVALID_ARG;
    }

    return SNE_OK;
}

/* AND Gate */
SneStatus sne_logic_and(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *result
) {
    SneStatus status =
        sne_logic_validate_binary(a, b, result);

    if (status != SNE_OK) {
        return status;
    }

    *result = (a == SNE_LOGIC_HIGH &&
               b == SNE_LOGIC_HIGH)
              ? SNE_LOGIC_HIGH : SNE_LOGIC_LOW;

    return SNE_OK;
}

/* OR Gate */
SneStatus sne_logic_or(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *result
) {
    SneStatus status =
        sne_logic_validate_binary(a, b, result);

    if (status != SNE_OK) {
        return status;
    }

    *result = (a == SNE_LOGIC_HIGH ||
               b == SNE_LOGIC_HIGH)
              ? SNE_LOGIC_HIGH : SNE_LOGIC_LOW;

    return SNE_OK;
}

/* NOT Gate */
SneStatus sne_logic_not(
    SneLogicLevel a,
    SneLogicLevel *result
) {
    SneStatus status =
        sne_logic_validate_unary(a, result);

    if (status != SNE_OK) {
        return status;
    }

    *result = (a == SNE_LOGIC_HIGH)
              ? SNE_LOGIC_LOW : SNE_LOGIC_HIGH;

    return SNE_OK;
}

/* NAND Gate */
SneStatus sne_logic_nand(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *result
) {
    SneStatus status =
        sne_logic_validate_binary(a, b, result);

    if (status != SNE_OK) {
        return status;
    }

    *result = (a == SNE_LOGIC_HIGH &&
               b == SNE_LOGIC_HIGH)
              ? SNE_LOGIC_LOW : SNE_LOGIC_HIGH;

    return SNE_OK;
}

/* NOR Gate */
SneStatus sne_logic_nor(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *result
) {
    SneStatus status =
        sne_logic_validate_binary(a, b, result);

    if (status != SNE_OK) {
        return status;
    }

    *result = (a == SNE_LOGIC_LOW &&
               b == SNE_LOGIC_LOW)
              ? SNE_LOGIC_HIGH : SNE_LOGIC_LOW;

    return SNE_OK;
}

/* XOR Gate */
SneStatus sne_logic_xor(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *result
) {
    SneStatus status =
        sne_logic_validate_binary(a, b, result);

    if (status != SNE_OK) {
        return status;
    }

    *result = (a != b)
              ? SNE_LOGIC_HIGH : SNE_LOGIC_LOW;

    return SNE_OK;
}

/* XNOR Gate */
SneStatus sne_logic_xnor(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *result
) {
    SneStatus status =
        sne_logic_validate_binary(a, b, result);

    if (status != SNE_OK) {
        return status;
    }

    *result = (a == b)
              ? SNE_LOGIC_HIGH : SNE_LOGIC_LOW;

    return SNE_OK;
}

/* Half Adder */
SneStatus sne_logic_half_adder(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *sum,
    SneLogicLevel *carry
) {
    SneLogicLevel temp_sum = SNE_LOGIC_LOW;
    SneLogicLevel temp_carry = SNE_LOGIC_LOW;
    SneStatus status = SNE_OK;

    if (sum == NULL || carry == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_logic_xor(a, b, &temp_sum);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_logic_and(a, b, &temp_carry);
    if (status != SNE_OK) {
        return status;
    }

    *sum = temp_sum;
    *carry = temp_carry;
    return SNE_OK;
}

/* Full Adder */
SneStatus sne_logic_full_adder(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel carry_in,
    SneLogicLevel *sum,
    SneLogicLevel *carry_out
) {
    SneLogicLevel sum1 = SNE_LOGIC_LOW;
    SneLogicLevel carry1 = SNE_LOGIC_LOW;
    SneLogicLevel final_sum = SNE_LOGIC_LOW;
    SneLogicLevel carry2 = SNE_LOGIC_LOW;
    SneLogicLevel final_carry_out = SNE_LOGIC_LOW;
    SneStatus status = SNE_OK;

    if (sum == NULL || carry_out == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_logic_half_adder(a, b, &sum1, &carry1);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_logic_half_adder(sum1, carry_in, &final_sum, &carry2);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_logic_or(carry1, carry2, &final_carry_out);
    if (status != SNE_OK) {
        return status;
    }

    *sum = final_sum;
    *carry_out = final_carry_out;
    return SNE_OK;
}
