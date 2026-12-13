#ifndef SNE_CORE_H
#define SNE_CORE_H

/* Core numerical type */
typedef double sne_real;

/* Unified engine status and error codes */
typedef enum {
    SNE_OK = 0,
    SNE_ERR_NULL_PTR,
    SNE_ERR_ALLOC_FAILED,
    SNE_ERR_INVALID_ARG,
    SNE_ERR_FILE_IO,
    SNE_ERR_INVALID_FORMAT,
    SNE_ERR_OUT_OF_RANGE,
    SNE_ERR_OVERFLOW,
    SNE_ERR_LOGIC_CYCLE
} SneStatus;

#endif /* SNE_CORE_H */