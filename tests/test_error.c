#include <stdio.h>
#include <string.h>
#include "core/sne_error.h"

static int check_status_message(SneStatus status, const char *expected_prefix)
{
    const char *msg = sne_status_to_string(status);

    if (msg == NULL) {
        printf("[FAIL] Status %d returned NULL\n", (int)status);
        return 1;
    }

    if (strncmp(msg, expected_prefix, strlen(expected_prefix)) != 0) {
        printf("[FAIL] Status %d: expected prefix '%s', got '%s'\n",
               (int)status, expected_prefix, msg);
        return 1;
    }

    printf("[PASS] %s\n", msg);
    return 0;
}

int main(void)
{
    int failures = 0;

    printf("=== Running Error Handling Unit Tests ===\n");

    failures += check_status_message(SNE_OK, "SNE_OK");
    failures += check_status_message(SNE_ERR_NULL_PTR, "SNE_ERR_NULL_PTR");
    failures += check_status_message(SNE_ERR_ALLOC_FAILED, "SNE_ERR_ALLOC_FAILED");
    failures += check_status_message(SNE_ERR_INVALID_ARG, "SNE_ERR_INVALID_ARG");
    failures += check_status_message(SNE_ERR_FILE_IO, "SNE_ERR_FILE_IO");
    failures += check_status_message(SNE_ERR_INVALID_FORMAT, "SNE_ERR_INVALID_FORMAT");
    failures += check_status_message(SNE_ERR_OUT_OF_RANGE, "SNE_ERR_OUT_OF_RANGE");
    failures += check_status_message(SNE_ERR_OVERFLOW, "SNE_ERR_OVERFLOW");
    failures += check_status_message(SNE_ERR_LOGIC_CYCLE, "SNE_ERR_LOGIC_CYCLE");

    /* Test unknown status codes */
    failures += check_status_message((SneStatus)999, "SNE_ERR_UNKNOWN");
    failures += check_status_message((SneStatus)-1, "SNE_ERR_UNKNOWN");

    if (failures == 0) {
        printf("=== All Error Handling Tests PASSED (11/11) ===\n");
        return 0;
    }

    printf("=== Error Handling Tests FAILED (%d failures) ===\n", failures);
    return 1;
}