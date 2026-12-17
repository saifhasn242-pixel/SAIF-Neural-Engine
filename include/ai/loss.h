#ifndef SNE_AI_LOSS_H
#define SNE_AI_LOSS_H

#include <stddef.h>
#include "core/sne_core.h"

/*
 * Stage 5.4 - loss functions.
 *
 * Both losses are means over the output vector, so the gradient already
 * carries the 1 / count factor and a learning rate needs no extra scaling.
 *
 *   LOSS_MSE           : L     = (1/n) * sum (a - y)^2
 *                        dL/da = 2 * (a - y) / n
 *
 *   LOSS_CROSS_ENTROPY : L     = -(1/n) * sum [ y*ln(a) + (1-y)*ln(1-a) ]
 *                        dL/da = (a - y) / (n * a * (1 - a))
 *
 * Cross entropy reads a prediction as a probability, so every predicted
 * value must lie in [0, 1]; anything else is rejected with
 * SNE_ERR_OUT_OF_RANGE. The logarithm and the division are evaluated on a
 * prediction clamped to [SNE_LOSS_EPS, 1 - SNE_LOSS_EPS], so a saturated
 * output stays finite instead of returning an infinity.
 *
 * Every function here is pure: no allocation and no global state.
 */

#define SNE_LOSS_EPS 1e-12

typedef enum {
    LOSS_MSE = 0,
    LOSS_CROSS_ENTROPY = 1
} LossType;

SneStatus sne_loss_type_is_valid(LossType loss_type);

SneStatus sne_loss_value(
    LossType loss_type,
    const sne_real *predicted,
    const sne_real *target,
    size_t count,
    sne_real *out_loss
);

SneStatus sne_loss_gradient(
    LossType loss_type,
    const sne_real *predicted,
    const sne_real *target,
    size_t count,
    sne_real *out_grad
);

/*
 * Scalar form of the gradient, used by backpropagation so that the output
 * layer needs no scratch buffer. count is the width of the output vector
 * and only supplies the 1 / count factor.
 */
SneStatus sne_loss_element_gradient(
    LossType loss_type,
    sne_real predicted,
    sne_real target,
    size_t count,
    sne_real *out_grad
);

#endif /* SNE_AI_LOSS_H */
