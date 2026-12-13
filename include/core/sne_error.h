#ifndef SNE_ERROR_H
#define SNE_ERROR_H

#include "core/sne_core.h"

/*
 * Converts a SneStatus code into a human-readable constant string.
 * Always returns a valid non-NULL string pointer.
 */
const char *sne_status_to_string(SneStatus status);

#endif /* SNE_ERROR_H */