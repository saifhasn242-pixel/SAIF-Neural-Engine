#include "platform/sne_dynlib.h"

#if defined(_WIN32)

#include <windows.h>

/*
 * A function pointer and an object pointer are different types in ISO C,
 * so the conversion goes through a union instead of a cast. That keeps
 * -Wpedantic quiet and it is the portable way to do this in C11.
 */
typedef union SneSymbolCast {
    FARPROC symbol;
    void   *object;
} SneSymbolCast;

int sne_dynlib_supported(void)
{
    return 1;
}

SneStatus sne_dynlib_open(const char *name, void **out_handle)
{
    HMODULE module;

    if (name == NULL || out_handle == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_handle = NULL;
    if (name[0] == '\0') {
        return SNE_ERR_INVALID_ARG;
    }

    module = LoadLibraryA(name);
    if (module == NULL) {
        return SNE_ERR_FILE_IO;
    }

    *out_handle = (void *)module;
    return SNE_OK;
}

SneStatus sne_dynlib_symbol(void *handle, const char *name, void **out_symbol)
{
    SneSymbolCast cast;

    if (handle == NULL || name == NULL || out_symbol == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_symbol = NULL;
    if (name[0] == '\0') {
        return SNE_ERR_INVALID_ARG;
    }

    cast.symbol = GetProcAddress((HMODULE)handle, name);
    if (cast.symbol == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    *out_symbol = cast.object;
    return SNE_OK;
}

void sne_dynlib_close(void *handle)
{
    if (handle == NULL) {
        return;
    }
    (void)FreeLibrary((HMODULE)handle);
}

#else

int sne_dynlib_supported(void)
{
    return 0;
}

SneStatus sne_dynlib_open(const char *name, void **out_handle)
{
    if (name == NULL || out_handle == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_handle = NULL;
    return SNE_ERR_INVALID_ARG;
}

SneStatus sne_dynlib_symbol(void *handle, const char *name, void **out_symbol)
{
    if (handle == NULL || name == NULL || out_symbol == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    *out_symbol = NULL;
    return SNE_ERR_INVALID_ARG;
}

void sne_dynlib_close(void *handle)
{
    (void)handle;
}

#endif /* _WIN32 */
