#ifndef SNE_MEMORY_H
#define SNE_MEMORY_H

#include <stddef.h>
#include <stdlib.h>
#include "core/sne_core.h"

SneStatus sne_check_mul_overflow(
    size_t count,
    size_t elem_size,
    size_t *out_total
);

void *sne_alloc(
    size_t count,
    size_t elem_size,
    SneStatus *out_status
);

void *sne_calloc(
    size_t count,
    size_t elem_size,
    SneStatus *out_status
);

/* Free memory and reset the pointer to NULL. */
#define SNE_SAFE_FREE(ptr) \
    do {                   \
        free(ptr);         \
        (ptr) = NULL;      \
    } while (0)

#endif /* SNE_MEMORY_H */