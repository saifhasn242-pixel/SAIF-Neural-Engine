#ifndef SNE_MATH_OPS_H
#define SNE_MATH_OPS_H

#include <stddef.h>
#include <stdint.h>
#include "core/sne_core.h"

/* Standard mathematical constants (explicitly defined for strict ISO C11) */
#define SNE_PI      3.14159265358979323846
#define SNE_EPSILON 1e-9

/* Basic scalar utilities */
sne_real sne_abs(sne_real x);
sne_real sne_min(sne_real a, sne_real b);
sne_real sne_max(sne_real a, sne_real b);
sne_real sne_clamp(sne_real x, sne_real min_val, sne_real max_val);

/*
 * Numerical validation and comparison.
 *
 * sne_almost_equal uses absolute tolerance: |a - b| <= epsilon.
 * Note: Suitable for small-to-moderate magnitudes; relative tolerance
 * may be added in a later version for very large values.
 * Returns 0 if any argument is non-finite or if epsilon < 0.
 */
int sne_is_finite(sne_real x);
int sne_almost_equal(sne_real a, sne_real b, sne_real epsilon);

/*
 * Vector dot product with numerical safety checks:
 * - Returns SNE_ERR_NULL_PTR if a, b, or out_result is NULL.
 * - Returns SNE_ERR_INVALID_ARG if n == 0 or any element is non-finite.
 * - Returns SNE_ERR_OVERFLOW if any product or intermediate sum overflows.
 * On error (when out_result != NULL), *out_result is set to 0.0.
 */
SneStatus sne_dot_product(const sne_real *a, const sne_real *b,
                          size_t n, sne_real *out_result);

/*
 * Deterministic seeded PRNG.
 *
 * Preconditions & Safety:
 * - sne_rng_uniform: min_val and max_val must be finite (returns NAN otherwise).
 *   Swaps bounds if min_val > max_val and avoids overflow even when
 *   (max_val - min_val) exceeds finite double range.
 * - sne_rng_normal: mean and std_dev must be finite (returns NAN otherwise).
 *   Negative std_dev is converted to |std_dev|. Returns NAN if the final
 *   result overflows finite double range.
 */
void sne_rng_seed(uint32_t seed);
sne_real sne_rng_unit(void);
sne_real sne_rng_uniform(sne_real min_val, sne_real max_val);
sne_real sne_rng_normal(sne_real mean, sne_real std_dev);

#endif /* SNE_MATH_OPS_H */