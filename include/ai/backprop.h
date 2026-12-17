#ifndef SNE_AI_BACKPROP_H
#define SNE_AI_BACKPROP_H

#include <stddef.h>
#include "ai/loss.h"
#include "ai/neural_network.h"
#include "ai/nn_types.h"
#include "core/sne_core.h"

/*
 * Stage 5.4 - backpropagation and online SGD.
 *
 * sne_network_backward fills every layer delta from the output backwards:
 *
 *   output layer : delta = dL/da * act'(z)        scalar coupling
 *                  delta = (a - y) / n            softmax with cross entropy
 *   hidden layer : delta_i = act'(z_i) * sum_j W[j][i] * delta_j
 *
 * The softmax shortcut is the coupled form: the Jacobian of softmax times
 * the cross entropy gradient collapses to (a - y) / n. Softmax with
 * LOSS_MSE needs the full Jacobian and is rejected with SNE_ERR_INVALID_ARG,
 * as is softmax anywhere outside the output layer.
 *
 * sne_network_sgd_step applies one plain gradient descent step
 *
 *   w -= learning_rate * delta_out * a_in
 *   b -= learning_rate * delta_out
 *
 * using the deltas left by the last backward pass. Layer 0 has no stored
 * input, so the caller passes the same vector that was fed to the forward
 * pass. The learning rate must be finite and strictly positive.
 *
 * sne_network_train_step chains forward, loss, backward and the update for
 * one sample and reports the loss measured before the update.
 */

SneStatus sne_network_backward(
    Network *network,
    const sne_real *target,
    size_t target_count,
    LossType loss_type
);

SneStatus sne_network_sgd_step(
    Network *network,
    const sne_real *input,
    size_t input_count,
    sne_real learning_rate
);

SneStatus sne_network_train_step(
    Network *network,
    const sne_real *input,
    size_t input_count,
    const sne_real *target,
    size_t target_count,
    LossType loss_type,
    sne_real learning_rate,
    sne_real *out_loss
);

#endif /* SNE_AI_BACKPROP_H */
