#ifndef SNE_NN_TYPES_H
#define SNE_NN_TYPES_H

#include <stddef.h>
#include "core/sne_core.h"

/* Supported activation functions */
typedef enum {
    ACT_RELU = 0,
    ACT_SIGMOID = 1,
    ACT_SOFTMAX = 2
} ActivationType;

/* Neural network layer */
typedef struct {
    size_t input_size;
    size_t output_size;

    ActivationType act_type;

    sne_real *weights;
    sne_real *biases;

    sne_real *z;
    sne_real *a;
    sne_real *delta;
} Layer;

/* Complete neural network */
typedef struct {
    size_t num_layers;
    Layer *layers;
} Network;

#endif /* SNE_NN_TYPES_H */
