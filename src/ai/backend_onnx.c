#include "ai/backend_onnx.h"

#if !defined(SNE_WITH_ONNX)

int sne_backend_onnx_compiled(void)
{
    return 0;
}

const SneAdapterOps *sne_backend_onnx_ops(void)
{
    return NULL;
}

SneStatus sne_backend_onnx_register(void)
{
    return SNE_ERR_INVALID_ARG;
}

#else

#error "SNE_WITH_ONNX is defined but the ONNX Runtime body lands in Stage 6.5"

#endif /* SNE_WITH_ONNX */
