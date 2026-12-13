#include <stdio.h>
#include <math.h>
#include <float.h>
#include "core/math_ops.h"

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
    SneStatus status = SNE_OK;
    sne_real result = 0.0;
    const sne_real v1[3] = {1.0, 2.0, 3.0};
    const sne_real v2[3] = {4.0, 5.0, 6.0};
    int i = 0;

    printf("=== Running Engineering Math Unit Tests ===\n");

    /* 1. Basic scalar utilities */
    failures += check_cond(sne_abs(-7.5) == 7.5 && sne_abs(0.0) == 0.0 && sne_abs(4.2) == 4.2,
                           "sne_abs: negative, zero, and positive");

    failures += check_cond(sne_min(-2.0, 5.0) == -2.0 && sne_max(-2.0, 5.0) == 5.0,
                           "sne_min and sne_max: basic comparison");

    failures += check_cond(sne_clamp(-5.0, 0.0, 10.0) == 0.0,
                           "sne_clamp: clamps below lower bound");

    failures += check_cond(sne_clamp(4.5, 0.0, 10.0) == 4.5,
                           "sne_clamp: keeps value inside bounds");

    failures += check_cond(sne_clamp(15.0, 0.0, 10.0) == 10.0,
                           "sne_clamp: clamps above upper bound");

    failures += check_cond(sne_clamp(15.0, 10.0, 0.0) == 10.0,
                           "sne_clamp: handles reversed bounds safely");

    /* 2. Numerical validation and comparison */
    failures += check_cond(sne_is_finite(123.456) == 1 && sne_is_finite(0.0) == 1,
                           "sne_is_finite: accepts finite numbers");

    failures += check_cond(sne_is_finite(INFINITY) == 0 && sne_is_finite(NAN) == 0,
                           "sne_is_finite: rejects INFINITY and NAN");

    failures += check_cond(sne_almost_equal(0.1 + 0.2, 0.3, SNE_EPSILON) == 1,
                           "sne_almost_equal: 0.1 + 0.2 matches 0.3 within epsilon");

    failures += check_cond(sne_almost_equal(1.0, 1.01, 1e-4) == 0,
                           "sne_almost_equal: rejects unequal values");

    failures += check_cond(sne_almost_equal(1.0, 1.0, -1e-6) == 0 &&
                           sne_almost_equal(NAN, NAN, SNE_EPSILON) == 0,
                           "sne_almost_equal: rejects negative epsilon and NAN");

    /* 3. Vector dot product + numerical safety */
    status = sne_dot_product(v1, v2, 3, &result);
    failures += check_cond(status == SNE_OK && sne_almost_equal(result, 32.0, SNE_EPSILON),
                           "sne_dot_product: computes [1,2,3] . [4,5,6] = 32.0");

    status = sne_dot_product(NULL, v2, 3, &result);
    failures += check_cond(status == SNE_ERR_NULL_PTR,
                           "sne_dot_product: rejects NULL input pointer");

    status = sne_dot_product(v1, v2, 0, &result);
    failures += check_cond(status == SNE_ERR_INVALID_ARG && result == 0.0,
                           "sne_dot_product: rejects zero length");

    {
        sne_real v_nan[2];
        sne_real v_ok[2] = {1.0, 2.0};
        v_nan[0] = 1.0;
        v_nan[1] = (sne_real)NAN;

        status = sne_dot_product(v_nan, v_ok, 2, &result);
        failures += check_cond(status == SNE_ERR_INVALID_ARG && result == 0.0,
                               "sne_dot_product: rejects non-finite element with SNE_ERR_INVALID_ARG");
    }

    {
        sne_real v_huge[2] = {DBL_MAX, DBL_MAX};
        sne_real v_two[2] = {2.0, 1.0};

        status = sne_dot_product(v_huge, v_two, 2, &result);
        failures += check_cond(status == SNE_ERR_OVERFLOW && result == 0.0,
                               "sne_dot_product: detects numeric overflow with SNE_ERR_OVERFLOW");
    }

    /* 4. Deterministic seeded PRNG */
    {
        sne_real seq1_a, seq1_b, seq2_a, seq2_b, seq3_a;

        sne_rng_seed(42U);
        seq1_a = sne_rng_unit();
        seq1_b = sne_rng_unit();

        sne_rng_seed(42U);
        seq2_a = sne_rng_unit();
        seq2_b = sne_rng_unit();

        sne_rng_seed(99U);
        seq3_a = sne_rng_unit();
        failures += check_cond(seq1_a == seq2_a && seq1_b == seq2_b,
                               "sne_rng_seed: same seed reproduces identical sequence");

        failures += check_cond(seq1_a != seq3_a,
                               "sne_rng_seed: different seeds produce different values");
    }

    /* 5. Uniform range, non-finite bounds, and extreme span [-DBL_MAX, DBL_MAX] */
    {
        int all_in_range = 1;
        int extreme_ok = 1;

        sne_rng_seed(1234U);
        for (i = 0; i < 1000; ++i) {
            sne_real val = sne_rng_uniform(-2.5, 3.5);
            if (!sne_is_finite(val) || val < -2.5 || val > 3.5) {
                all_in_range = 0;
                break;
            }
        }
        failures += check_cond(all_in_range,
                               "sne_rng_uniform: 1000 samples stay within [-2.5, 3.5]");

        failures += check_cond(!sne_is_finite(sne_rng_uniform((sne_real)NAN, 1.0)) &&
                               !sne_is_finite(sne_rng_uniform(0.0, (sne_real)INFINITY)),
                               "sne_rng_uniform: rejects non-finite bounds with NAN");

        sne_rng_seed(77U);
        for (i = 0; i < 1000; ++i) {
            sne_real val = sne_rng_uniform(-DBL_MAX, DBL_MAX);
            if (!sne_is_finite(val)) {
                extreme_ok = 0;
                break;
            }
        }
        failures += check_cond(extreme_ok,
                               "sne_rng_uniform: handles [-DBL_MAX, DBL_MAX] without span overflow");
    }

    /* 6. Normal distribution (Box-Muller), negative std equivalence, and overflow */
    {
        const int n_samples = 2000;
        sne_real sum = 0.0;
        sne_real sum_sq = 0.0;
        sne_real mean = 0.0;
        sne_real variance = 0.0;
        sne_real std_dev = 0.0;
        int all_finite = 1;

        sne_rng_seed(42U);
        for (i = 0; i < n_samples; ++i) {
            sne_real val = sne_rng_normal(0.0, 1.0);
            if (!sne_is_finite(val)) {
                all_finite = 0;
                break;
            }
            sum += val;
            sum_sq += val * val;
        }

        mean = sum / (sne_real)n_samples;
        variance = (sum_sq / (sne_real)n_samples) - (mean * mean);
        std_dev = (variance > 0.0) ? sqrt(variance) : 0.0;

        failures += check_cond(all_finite && sne_abs(mean) < 0.15 &&
                               std_dev > 0.85 && std_dev < 1.15,
                               "sne_rng_normal: 2000 samples match N(0,1) mean & std");

        failures += check_cond(!sne_is_finite(sne_rng_normal((sne_real)NAN, 1.0)) &&
                               !sne_is_finite(sne_rng_normal(0.0, (sne_real)INFINITY)),
                               "sne_rng_normal: rejects non-finite params with NAN");

        /* Exact sequence equivalence check between positive and negative std_dev */
        {
            sne_real pos_samples[5];
            sne_real neg_samples[5];
            int identical = 1;

            sne_rng_seed(42U);
            for (i = 0; i < 5; ++i) {
                pos_samples[i] = sne_rng_normal(5.0, 2.0);
            }

            sne_rng_seed(42U);
            for (i = 0; i < 5; ++i) {
                neg_samples[i] = sne_rng_normal(5.0, -2.0);
                if (neg_samples[i] != pos_samples[i]) {
                    identical = 0;
                }
            }

            failures += check_cond(identical,
                                   "sne_rng_normal: negative std_dev matches positive std_dev sequence");
        }

        /* Overflow detection: seed 42 yields z0 > 1.0, so 0.0 + DBL_MAX * z0 overflows */
        sne_rng_seed(42U);
        failures += check_cond(!sne_is_finite(sne_rng_normal(0.0, DBL_MAX)),
                               "sne_rng_normal: returns NAN on arithmetic overflow");
    }

    if (failures == 0) {
        printf("=== All Engineering Math Tests PASSED (25/25) ===\n");
        return 0;
    }

    printf("=== Engineering Math Tests FAILED (%d failures) ===\n", failures);
    return 1;
}
