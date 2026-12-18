#ifndef SNE_DYNLIB_H
#define SNE_DYNLIB_H

#include <stddef.h>

#include "core/sne_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The only platform specific seam in the engine.
 *
 * Everything else is ISO C11 and the Standard C Library. Loading a shared
 * library at run time has no Standard C equivalent, so the three calls
 * below are the whole surface: open, symbol, close. On a platform that is
 * not Windows they compile to stubs that refuse with SNE_ERR_INVALID_ARG,
 * so the engine still builds and every other test still runs.
 *
 * sne_dynlib_open returns SNE_ERR_FILE_IO when the library is absent and
 * SNE_ERR_INVALID_ARG when the name is empty. sne_dynlib_symbol returns
 * SNE_ERR_INVALID_FORMAT when the library does not export the name, which
 * is how a caller learns that the library is not the shape it expected.
 * sne_dynlib_close accepts NULL and does nothing.
 */

SneStatus sne_dynlib_open(const char *name, void **out_handle);
SneStatus sne_dynlib_symbol(void *handle, const char *name, void **out_symbol);
void      sne_dynlib_close(void *handle);

int sne_dynlib_supported(void);

#ifdef __cplusplus
}
#endif

#endif /* SNE_DYNLIB_H */
