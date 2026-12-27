#include <stdint.h>
#include <stdlib.h>
#include "core/sne_memory.h"

#if defined(SNE_MEMORY_TRACK)
static size_t live_blocks = 0U;
static size_t alloc_calls = 0U;
static size_t fail_at = 0U;
#endif

static void set_status(SneStatus *out_status, SneStatus status)
{
    if (out_status != NULL) {
        *out_status = status;
    }
}

/*
 * Return non-zero when this allocation must fail on purpose.
 * Only the tracked build can inject a failure.
 */
static int should_fail(void)
{
#if defined(SNE_MEMORY_TRACK)
    ++alloc_calls;

    if (fail_at != 0U && alloc_calls == fail_at) {
        return 1;
    }
#endif

    return 0;
}

static void note_acquire(void)
{
#if defined(SNE_MEMORY_TRACK)
    ++live_blocks;
#endif
}

static void note_release(void)
{
#if defined(SNE_MEMORY_TRACK)
    if (live_blocks > 0U) {
        --live_blocks;
    }
#endif
}

SneStatus sne_check_mul_overflow(
    size_t count,
    size_t elem_size,
    size_t *out_total)
{
    if (out_total == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (count > 0 && elem_size > SIZE_MAX / count) {
        *out_total = 0;
        return SNE_ERR_OVERFLOW;
    }

    *out_total = count * elem_size;
    return SNE_OK;
}

void *sne_alloc(
    size_t count,
    size_t elem_size,
    SneStatus *out_status)
{
    size_t total_bytes = 0;
    void *ptr;

    if (count == 0 || elem_size == 0) {
        set_status(out_status, SNE_ERR_INVALID_ARG);
        return NULL;
    }

    if (sne_check_mul_overflow(
            count, elem_size, &total_bytes) != SNE_OK) {
        set_status(out_status, SNE_ERR_OVERFLOW);
        return NULL;
    }

    if (should_fail()) {
        set_status(out_status, SNE_ERR_ALLOC_FAILED);
        return NULL;
    }

    ptr = malloc(total_bytes);

    if (ptr == NULL) {
        set_status(out_status, SNE_ERR_ALLOC_FAILED);
        return NULL;
    }

    note_acquire();
    set_status(out_status, SNE_OK);
    return ptr;
}

void *sne_calloc(
    size_t count,
    size_t elem_size,
    SneStatus *out_status)
{
    size_t total_bytes = 0;
    void *ptr;

    if (count == 0 || elem_size == 0) {
        set_status(out_status, SNE_ERR_INVALID_ARG);
        return NULL;
    }

    if (sne_check_mul_overflow(
            count, elem_size, &total_bytes) != SNE_OK) {
        set_status(out_status, SNE_ERR_OVERFLOW);
        return NULL;
    }

    if (should_fail()) {
        set_status(out_status, SNE_ERR_ALLOC_FAILED);
        return NULL;
    }

    ptr = calloc(count, elem_size);

    if (ptr == NULL) {
        set_status(out_status, SNE_ERR_ALLOC_FAILED);
        return NULL;
    }

    note_acquire();
    set_status(out_status, SNE_OK);
    return ptr;
}

void sne_release(void *ptr)
{
    if (ptr == NULL) {
        return;
    }

    note_release();
    free(ptr);
}

#if defined(SNE_MEMORY_TRACK)

size_t sne_memory_live_blocks(void)
{
    return live_blocks;
}

void sne_memory_fail_at(size_t index)
{
    fail_at = index;
    alloc_calls = 0U;
}

void sne_memory_fail_clear(void)
{
    fail_at = 0U;
    alloc_calls = 0U;
}

#endif /* SNE_MEMORY_TRACK */
