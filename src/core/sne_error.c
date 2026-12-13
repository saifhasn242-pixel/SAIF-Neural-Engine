#include "core/sne_error.h"

const char *sne_status_to_string(SneStatus status)
{
    switch (status) {
        case SNE_OK:
            return "SNE_OK: Operation completed successfully";
        case SNE_ERR_NULL_PTR:
            return "SNE_ERR_NULL_PTR: Null pointer passed";
        case SNE_ERR_ALLOC_FAILED:
            return "SNE_ERR_ALLOC_FAILED: Memory allocation failed";
        case SNE_ERR_INVALID_ARG:
            return "SNE_ERR_INVALID_ARG: Invalid argument";
        case SNE_ERR_FILE_IO:
            return "SNE_ERR_FILE_IO: File I/O error";
        case SNE_ERR_INVALID_FORMAT:
            return "SNE_ERR_INVALID_FORMAT: Invalid file or data format";
        case SNE_ERR_OUT_OF_RANGE:
            return "SNE_ERR_OUT_OF_RANGE: Value or index out of range";
        case SNE_ERR_OVERFLOW:
            return "SNE_ERR_OVERFLOW: Arithmetic or size overflow detected";
        case SNE_ERR_LOGIC_CYCLE:
            return "SNE_ERR_LOGIC_CYCLE: Combinational logic cycle detected";
        default:
            return "SNE_ERR_UNKNOWN: Unknown status code";
    }
}