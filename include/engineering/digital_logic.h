#ifndef SNE_DIGITAL_LOGIC_H
#define SNE_DIGITAL_LOGIC_H

#include "core/sne_core.h"

/* Digital Logic Levels */
typedef enum {
    SNE_LOGIC_LOW = 0,
    SNE_LOGIC_HIGH = 1
} SneLogicLevel;

/* Basic Logic Gates */

SneStatus sne_logic_and(
    SneLogicLevel a, SneLogicLevel b,
    SneLogicLevel *result
);

SneStatus sne_logic_or(
    SneLogicLevel a, SneLogicLevel b,
    SneLogicLevel *result
);

SneStatus sne_logic_not(
    SneLogicLevel a,
    SneLogicLevel *result
);

SneStatus sne_logic_nand(
    SneLogicLevel a, SneLogicLevel b,
    SneLogicLevel *result
);

SneStatus sne_logic_nor(
    SneLogicLevel a, SneLogicLevel b,
    SneLogicLevel *result
);

SneStatus sne_logic_xor(
    SneLogicLevel a, SneLogicLevel b,
    SneLogicLevel *result
);

SneStatus sne_logic_xnor(
    SneLogicLevel a, SneLogicLevel b,
    SneLogicLevel *result
);

/* Arithmetic Circuits */

SneStatus sne_logic_half_adder(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel *sum,
    SneLogicLevel *carry
);

SneStatus sne_logic_full_adder(
    SneLogicLevel a,
    SneLogicLevel b,
    SneLogicLevel carry_in,
    SneLogicLevel *sum,
    SneLogicLevel *carry_out
);

#endif /* SNE_DIGITAL_LOGIC_H */