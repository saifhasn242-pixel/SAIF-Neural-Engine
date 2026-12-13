#include <math.h>
#include "core/math_ops.h"

/* Internal deterministic PRNG state (32-bit LCG) */
static uint32_t g_rng_state = UINT32_C(1);

sne_real sne_abs(sne_real x)
{
    return (x < 0.0) ? -x : x;
}

sne_real sne_min(sne_real a, sne_real b)
{
    return (a < b) ? a : b;
}

sne_real sne_max(sne_real a, sne_real b)
{
    return (a > b) ? a : b;
}

sne_real sne_clamp(sne_real x, sne_real min_val, sne_real max_val)
{
    if (min_val > max_val) {
        sne_real temp = min_val;
        min_val = max_val;
        max_val = temp;
    }

    if (x < min_val) {
        return min_val;
    }
    if (x > max_val) {
        return max_val;
    }
    return x;
}

int sne_is_finite(sne_real x)
{
    return isfinite(x) ? 1 : 0;
}

int sne_almost_equal(sne_real a, sne_real b, sne_real epsilon)
{
    if (!sne_is_finite(a) || !sne_is_finite(b) || !sne_is_finite(epsilon)) {
        return 0;
    }
    if (epsilon < 0.0) {
        return 0;
    }

    return (fabs(a - b) <= epsilon) ? 1 : 0;
}

SneStatus sne_dot_product(const sne_real *a, const sne_real *b,
                          size_t n, sne_real *out_result)
{
    sne_real sum = 0.0;
    size_t i = 0;

    if (a == NULL || b == NULL || out_result == NULL) {
        return SNE_ERR_NULL_PTR;
    }
    if (n == 0) {
        *out_result = 0.0;
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0; i < n; ++i) {
        sne_real prod = 0.0;

        if (!sne_is_finite(a[i]) || !sne_is_finite(b[i])) {
            *out_result = 0.0;
            return SNE_ERR_INVALID_ARG;
        }

        prod = a[i] * b[i];
        if (!sne_is_finite(prod)) {
            *out_result = 0.0;
            return SNE_ERR_OVERFLOW;
        }

        sum += prod;
        if (!sne_is_finite(sum)) {
            *out_result = 0.0;
            return SNE_ERR_OVERFLOW;
        }
    }

    *out_result = sum;
    return SNE_OK;
}

void sne_rng_seed(uint32_t seed)
{
    g_rng_state = seed;
}

sne_real sne_rng_unit(void)
{
    /* Unsigned 32-bit wrap-around arithmetic is strictly defined in ISO C11 */
    g_rng_state = g_rng_state * UINT32_C(1664525) + UINT32_C(1013904223);

    /* Strictly in (0.0, 1.0) so log(u1) in Box-Muller is always safe */
    return ((sne_real)g_rng_state + 1.0) / 4294967297.0;
}

sne_real sne_rng_uniform(sne_real min_val, sne_real max_val)
{
    sne_real u = 0.0;
    sne_real span = 0.0;

    if (!sne_is_finite(min_val) || !sne_is_finite(max_val)) {
        return (sne_real)NAN;
    }

    if (min_val > max_val) {
        sne_real temp = min_val;
        min_val = max_val;
        max_val = temp;
    }

    if (min_val == max_val) {
        return min_val;
    }

    u = sne_rng_unit();
    span = max_val - min_val;

    if (sne_is_finite(span)) {
        return min_val + u * span;
    }

    /*
     * Overflow-safe fallback when (max_val - min_val) overflows:
     * Since both bounds are finite and min_val < max_val, min_val < 0 < max_val.
     * Both scaled terms have smaller magnitude and opposite signs, so their sum
     * is guaranteed finite and within [min_val, max_val].
     */
    return (1.0 - u) * min_val + u * max_val;
}

sne_real sne_rng_normal(sne_real mean, sne_real std_dev)
{
    sne_real u1 = 0.0;
    sne_real u2 = 0.0;
    sne_real z0 = 0.0;
    sne_real result = 0.0;

    if (!sne_is_finite(mean) || !sne_is_finite(std_dev)) {
        return (sne_real)NAN;
    }

    if (std_dev < 0.0) {
        std_dev = -std_dev;
    }

    u1 = sne_rng_unit();
    u2 = sne_rng_unit();
    z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * SNE_PI * u2);
    result = mean + std_dev * z0;

    if (!sne_is_finite(result)) {
        return (sne_real)NAN;
    }

    return result;
}