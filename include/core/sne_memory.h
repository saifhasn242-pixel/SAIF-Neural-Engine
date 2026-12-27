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

/*
 * Release a block obtained from sne_alloc or sne_calloc.
 * A NULL pointer is accepted and does nothing.
 */
void sne_release(void *ptr);

/*
 * Free memory and reset the pointer to NULL.
 *
 * The tracked build routes the release through sne_release so that the
 * live-block counter sees it. The default build keeps calling free
 * directly, so its behaviour and its link dependencies are unchanged.
 */
#if defined(SNE_MEMORY_TRACK)

#define SNE_SAFE_FREE(ptr) \
    do {                   \
        sne_release(ptr);  \
        (ptr) = NULL;      \
    } while (0)

/* Live blocks currently owned through this module. */
size_t sne_memory_live_blocks(void);

/* Make the allocation whose 1-based index is index fail. 0 disables. */
void sne_memory_fail_at(size_t index);

/* Disable failure injection and reset the allocation counter. */
void sne_memory_fail_clear(void);

#else

#define SNE_SAFE_FREE(ptr) \
    do {                   \
        free(ptr);         \
        (ptr) = NULL;      \
    } while (0)

#endif /* SNE_MEMORY_TRACK */

#endif /* SNE_MEMORY_H */
