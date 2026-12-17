#ifndef SNE_ACTIVATION_H
#define SNE_ACTIVATION_H

#include <stddef.h>
#include "ai/nn_types.h"
#include "core/sne_core.h"

/*
 * Stage 5.2 - activation functions.
 *
 * Every function here is pure: it reads its arguments and writes only
 * through its out parameters. No allocation and no global state.
 *
 * ACT_SOFTMAX is defined over a whole vector, so it is only meaningful
 * through sne_activation_apply_vector. sne_activation_apply returns
 * SNE_ERR_INVALID_ARG for ACT_SOFTMAX because one element has no softmax.
 */

int sne_activation_is_valid(ActivationType act_type);

SneStatus sne_activation_apply(
    ActivationType act_type,
    sne_real z,
    sne_real *out_a
);

SneStatus sne_activation_apply_vector(
    ActivationType act_type,
    const sne_real *z,
    sne_real *out_a,
    size_t count
);

/*
 * Scalar derivative used by backpropagation in Stage 5.4.
 * ACT_RELU uses z, ACT_SIGMOID uses the stored activation a.
 * ACT_SOFTMAX has a Jacobian rather than a scalar derivative and is
 * rejected with SNE_ERR_INVALID_ARG.
 */
SneStatus sne_activation_derivative(
    ActivationType act_type,
    sne_real z,
    sne_real a,
    sne_real *out_value
);

#endif /* SNE_ACTIVATION_H */
