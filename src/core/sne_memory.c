#include <stdint.h>
#include <stdlib.h>
#include "core/sne_memory.h"

static void set_status(SneStatus *out_status, SneStatus status)
{
    if (out_status != NULL) {
        *out_status = status;
    }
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

    if (count == 0 || elem_size == 0) {
        set_status(out_status, SNE_ERR_INVALID_ARG);
        return NULL;
    }

    if (sne_check_mul_overflow(
            count, elem_size, &total_bytes) != SNE_OK) {
        set_status(out_status, SNE_ERR_OVERFLOW);
        return NULL;
    }

    void *ptr = malloc(total_bytes);

    if (ptr == NULL) {
        set_status(out_status, SNE_ERR_ALLOC_FAILED);
        return NULL;
    }

    set_status(out_status, SNE_OK);
    return ptr;
}

void *sne_calloc(
    size_t count,
    size_t elem_size,
    SneStatus *out_status)
{
    size_t total_bytes = 0;

    if (count == 0 || elem_size == 0) {
        set_status(out_status, SNE_ERR_INVALID_ARG);
        return NULL;
    }

    if (sne_check_mul_overflow(
            count, elem_size, &total_bytes) != SNE_OK) {
        set_status(out_status, SNE_ERR_OVERFLOW);
        return NULL;
    }

    void *ptr = calloc(count, elem_size);

    if (ptr == NULL) {
        set_status(out_status, SNE_ERR_ALLOC_FAILED);
        return NULL;
    }

    set_status(out_status, SNE_OK);
    return ptr;
}