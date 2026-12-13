#include <stdio.h>
#include <stdint.h>
#include "core/sne_memory.h"

static int check_cond(int condition, const char *test_name)
{
    if (!condition) {
        printf("[FAIL] %s\n", test_name);
        return 1;
    }

    printf("[PASS] %s\n", test_name);
    return 0;
}

int main(void)
{
    int failures = 0;
    size_t total = 0;
    SneStatus status = SNE_OK;
    sne_real *arr = NULL;

    printf("=== Running Memory Management Unit Tests ===\n");

    /* 1. Overflow helper tests */
    status = sne_check_mul_overflow(10, sizeof(sne_real), &total);
    failures += check_cond(
        status == SNE_OK && total == 10 * sizeof(sne_real),
        "sne_check_mul_overflow: valid multiplication");

    status = sne_check_mul_overflow(0, 100, &total);
    failures += check_cond(
        status == SNE_OK && total == 0,
        "sne_check_mul_overflow: zero count");

    status = sne_check_mul_overflow(10, 10, NULL);
    failures += check_cond(
        status == SNE_ERR_NULL_PTR,
        "sne_check_mul_overflow: NULL output pointer");

    status = sne_check_mul_overflow(SIZE_MAX, 2, &total);
    failures += check_cond(
        status == SNE_ERR_OVERFLOW && total == 0,
        "sne_check_mul_overflow: detects overflow");

    /* 2. sne_alloc and safe free */
    arr = sne_alloc(5, sizeof(sne_real), &status);
    failures += check_cond(
        arr != NULL && status == SNE_OK,
        "sne_alloc: valid array allocation");

    if (arr != NULL) {
        arr[0] = 3.14;
        arr[4] = 2.71;

        failures += check_cond(
            arr[0] == 3.14 && arr[4] == 2.71,
            "sne_alloc: read/write allocated elements");
    }

    SNE_SAFE_FREE(arr);

    failures += check_cond(
        arr == NULL,
        "SNE_SAFE_FREE: resets pointer to NULL");

    SNE_SAFE_FREE(arr);

    failures += check_cond(
        arr == NULL,
        "SNE_SAFE_FREE: safe when called again on NULL");

    /* 3. sne_calloc zero-initialization */
    arr = sne_calloc(4, sizeof(sne_real), &status);

    failures += check_cond(
        arr != NULL && status == SNE_OK,
        "sne_calloc: valid array allocation");

    if (arr != NULL) {
        int all_zero = (
            arr[0] == 0.0 &&
            arr[1] == 0.0 &&
            arr[2] == 0.0 &&
            arr[3] == 0.0
        );

        failures += check_cond(
            all_zero,
            "sne_calloc: all elements initialized to 0.0");
    }

    SNE_SAFE_FREE(arr);

    /* 4. Invalid arguments and overflow */
    arr = sne_alloc(0, sizeof(sne_real), &status);

    failures += check_cond(
        arr == NULL && status == SNE_ERR_INVALID_ARG,
        "sne_alloc: rejects zero count");

    arr = sne_calloc(10, 0, &status);

    failures += check_cond(
        arr == NULL && status == SNE_ERR_INVALID_ARG,
        "sne_calloc: rejects zero elem_size");

    arr = sne_alloc(SIZE_MAX, sizeof(sne_real), &status);

    failures += check_cond(
        arr == NULL && status == SNE_ERR_OVERFLOW,
        "sne_alloc: rejects integer overflow");

    arr = sne_calloc(SIZE_MAX, sizeof(sne_real), &status);

    failures += check_cond(
        arr == NULL && status == SNE_ERR_OVERFLOW,
        "sne_calloc: rejects integer overflow");

    /* 5. Optional NULL status pointer */
    arr = sne_alloc(2, sizeof(sne_real), NULL);

    failures += check_cond(
        arr != NULL,
        "sne_alloc: works when out_status is NULL");

    SNE_SAFE_FREE(arr);

    if (failures == 0) {
        printf("=== All Memory Management Tests PASSED (15/15) ===\n");
        return 0;
    }

    printf("=== Memory Management Tests FAILED (%d failures) ===\n",
           failures);

    return 1;
}