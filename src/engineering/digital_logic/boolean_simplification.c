#include "engineering/boolean_simplification.h"
#include "core/sne_memory.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Quine-McCluskey term:
 * value: fixed bits
 * dash:  bits eliminated by combining
 */
typedef struct SneQmTerm {
    uint32_t value;
    uint32_t dash;
    int used;
} SneQmTerm;

typedef struct SneQmList {
    SneQmTerm *items;
    size_t count;
} SneQmList;

/* Bound intermediate storage to avoid uncontrolled memory growth. */
#define SNE_QM_MAX_TERMS 8192U
#define SNE_QM_MAX_PAIR_CHECKS 10000000U

static SneStatus sne_qm_append(
    SneQmList *list,
    SneQmTerm term
)
{
    SneQmTerm *new_items;
    size_t new_count;
    size_t bytes;
    SneStatus status;

    if (list == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    /* Avoid duplicate terms in the same generation. */
    for (size_t i = 0U; i < list->count; ++i) {
        if (list->items[i].value == term.value &&
            list->items[i].dash == term.dash) {
            return SNE_OK;
        }
    }

    if (list->count >= SNE_QM_MAX_TERMS) {
        return SNE_ERR_OVERFLOW;
    }

    new_count = list->count + 1U;

    status = sne_check_mul_overflow(
        new_count,
        sizeof(*list->items),
        &bytes
    );

    if (status != SNE_OK) {
        return status;
    }

    new_items = sne_alloc(
        new_count,
        sizeof(*list->items),
        &status
    );

    if (new_items == NULL) {
        return status;
    }

    if (list->count > 0U) {
        memcpy(
            new_items,
            list->items,
            list->count * sizeof(*list->items)
        );
    }

    new_items[list->count] = term;

    SNE_SAFE_FREE(list->items);
    list->items = new_items;
    list->count = new_count;

    return SNE_OK;
}

static int sne_qm_can_combine(
    const SneQmTerm *a,
    const SneQmTerm *b,
    uint32_t *out_value
)
{
    uint32_t difference;

    if (a->dash != b->dash) {
        return 0;
    }

    difference = a->value ^ b->value;

    /* Exactly one differing bit, and it is not already a dash. */
    if (difference == 0U ||
        (difference & (difference - 1U)) != 0U ||
        (difference & a->dash) != 0U) {
        return 0;
    }

    *out_value = a->value & ~difference;
    return 1;
}

static int sne_qm_covers(
    const SneQmTerm *term,
    size_t minterm
)
{
    uint32_t fixed_mask = ~term->dash;

    return (((uint32_t)minterm & fixed_mask) ==
            (term->value & fixed_mask));
}

static void sne_qm_destroy_list(SneQmList *list)
{
    if (list == NULL) {
        return;
    }

    SNE_SAFE_FREE(list->items);
    list->count = 0U;
}

SneStatus sne_boolean_simplify_sop(
    const SneTruthTable *table,
    SneBooleanExpression *out_expression
)
{
    SneQmList current = {NULL, 0U};
    SneQmList next = {NULL, 0U};
    SneQmList primes = {NULL, 0U};

    SneBooleanExpression result = {
        SNE_BOOLEAN_SOP, 0U, 0U, NULL
    };

    SneStatus status = SNE_OK;
    size_t high_count = 0U;
    size_t pair_checks = 0U;
    size_t selected_count = 0U;
    size_t num_rows;
    uint32_t input_mask;

    if (table == NULL || out_expression == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (table->outputs == NULL ||
        table->num_inputs == 0U ||
        table->num_inputs > SNE_TRUTH_TABLE_MAX_INPUTS) {
        return SNE_ERR_INVALID_ARG;
    }

    num_rows = ((size_t)1U) << table->num_inputs;
    input_mask = ((uint32_t)1U << table->num_inputs) - 1U;

    if (table->num_rows != num_rows) {
        return SNE_ERR_INVALID_ARG;
    }

    /* Validate and count HIGH rows. */
    for (size_t row = 0U; row < num_rows; ++row) {
        if (table->outputs[row] != SNE_LOGIC_LOW &&
            table->outputs[row] != SNE_LOGIC_HIGH) {
            return SNE_ERR_INVALID_ARG;
        }

        if (table->outputs[row] == SNE_LOGIC_HIGH) {
            ++high_count;
        }
    }

    result.num_inputs = table->num_inputs;

    /* Constant LOW function. */
    if (high_count == 0U) {
        result.num_terms = 0U;
        sne_boolean_expression_destroy(out_expression);
        *out_expression = result;
        return SNE_OK;
    }

    /* Constant HIGH function: one all-dash term. */
    if (high_count == num_rows) {
        result.num_terms = 1U;
        result.literals = sne_calloc(
            table->num_inputs,
            sizeof(*result.literals),
            &status
        );

        if (result.literals == NULL) {
            return status;
        }

        for (size_t col = 0U; col < table->num_inputs; ++col) {
            result.literals[col] =
                SNE_BOOLEAN_LITERAL_DONT_CARE;
        }

        sne_boolean_expression_destroy(out_expression);
        *out_expression = result;
        return SNE_OK;
    }

    /* Initial generation: one term per HIGH minterm. */
    for (size_t row = 0U; row < num_rows; ++row) {
        SneQmTerm term;

        if (table->outputs[row] != SNE_LOGIC_HIGH) {
            continue;
        }

        term.value = (uint32_t)row & input_mask;
        term.dash = 0U;
        term.used = 0;

        status = sne_qm_append(&current, term);
        if (status != SNE_OK) {
            goto cleanup;
        }
    }

    /*
     * Combine terms generation by generation.
     * Uncombined terms become prime implicants.
     */
    while (current.count > 0U) {
        next.count = 0U;

        for (size_t i = 0U; i < current.count; ++i) {
            current.items[i].used = 0;
        }

        for (size_t i = 0U; i < current.count; ++i) {
            for (size_t j = i + 1U; j < current.count; ++j) {
                uint32_t combined_value;
                SneQmTerm combined;

                ++pair_checks;

                if (pair_checks > SNE_QM_MAX_PAIR_CHECKS) {
                    status = SNE_ERR_OVERFLOW;
                    goto cleanup;
                }

                if (!sne_qm_can_combine(
                        &current.items[i],
                        &current.items[j],
                        &combined_value)) {
                    continue;
                }

                current.items[i].used = 1;
                current.items[j].used = 1;

                combined.value = combined_value;
                combined.dash =
                    current.items[i].dash |
                    (current.items[i].value ^
                     current.items[j].value);
                combined.used = 0;

                status = sne_qm_append(&next, combined);
                if (status != SNE_OK) {
                    goto cleanup;
                }
            }
        }

        for (size_t i = 0U; i < current.count; ++i) {
            if (!current.items[i].used) {
                status = sne_qm_append(
                    &primes,
                    current.items[i]
                );

                if (status != SNE_OK) {
                    goto cleanup;
                }
            }
        }

        sne_qm_destroy_list(&current);
        current = next;
        next.items = NULL;
        next.count = 0U;
    }

    /*
     * Greedy prime-implicant cover:
     * repeatedly select the prime covering the largest
     * number of currently uncovered HIGH minterms.
     */
    {
        SneStatus cover_status = SNE_OK;
        SneStatus select_status = SNE_OK;

        unsigned char *covered = sne_calloc(
            num_rows,
            sizeof(*covered),
            &cover_status
        );

        unsigned char *selected = sne_calloc(
            primes.count,
            sizeof(*selected),
            &select_status
        );

        if (covered == NULL || selected == NULL) {
            status = (covered == NULL)
                ? cover_status
                : select_status;

            if (status == SNE_OK) {
                status = SNE_ERR_ALLOC_FAILED;
            }

            SNE_SAFE_FREE(covered);
            SNE_SAFE_FREE(selected);
            goto cleanup;
        }

        while (1) {
            size_t best_index = SIZE_MAX;
            size_t best_gain = 0U;

            for (size_t p = 0U; p < primes.count; ++p) {
                size_t gain = 0U;

                if (selected[p]) {
                    continue;
                }

                for (size_t row = 0U; row < num_rows; ++row) {
                    if (table->outputs[row] == SNE_LOGIC_HIGH &&
                        !covered[row] &&
                        sne_qm_covers(&primes.items[p], row)) {
                        ++gain;
                    }
                }

                if (gain > best_gain) {
                    best_gain = gain;
                    best_index = p;
                }
            }

            if (best_index == SIZE_MAX || best_gain == 0U) {
                break;
            }

            selected[best_index] = 1U;
            ++selected_count;

            for (size_t row = 0U; row < num_rows; ++row) {
                if (table->outputs[row] == SNE_LOGIC_HIGH &&
                    sne_qm_covers(&primes.items[best_index], row)) {
                    covered[row] = 1U;
                }
            }
        }

        /* Verify that every HIGH row is covered. */
        for (size_t row = 0U; row < num_rows; ++row) {
            if (table->outputs[row] == SNE_LOGIC_HIGH &&
                !covered[row]) {
                SNE_SAFE_FREE(covered);
                SNE_SAFE_FREE(selected);
                status = SNE_ERR_INVALID_FORMAT;
                goto cleanup;
            }
        }

        result.num_terms = selected_count;

        status = sne_check_mul_overflow(
            selected_count,
            table->num_inputs,
            &high_count
        );

        if (status != SNE_OK) {
            SNE_SAFE_FREE(covered);
            SNE_SAFE_FREE(selected);
            goto cleanup;
        }

        if (high_count > 0U) {
            result.literals = sne_calloc(
                high_count,
                sizeof(*result.literals),
                &status
            );

            if (result.literals == NULL) {
                SNE_SAFE_FREE(covered);
                SNE_SAFE_FREE(selected);
                goto cleanup;
            }
        }

        selected_count = 0U;

        for (size_t p = 0U; p < primes.count; ++p) {
            if (!selected[p]) {
                continue;
            }

            for (size_t col = 0U;
                 col < table->num_inputs;
                 ++col) {
                uint32_t bit =
                    (uint32_t)1U <<
                    (table->num_inputs - 1U - col);

                if ((primes.items[p].dash & bit) != 0U) {
                    result.literals[
                        selected_count * table->num_inputs + col
                    ] = SNE_BOOLEAN_LITERAL_DONT_CARE;
                } else if ((primes.items[p].value & bit) != 0U) {
                    result.literals[
                        selected_count * table->num_inputs + col
                    ] = SNE_BOOLEAN_LITERAL_POSITIVE;
                } else {
                    result.literals[
                        selected_count * table->num_inputs + col
                    ] = SNE_BOOLEAN_LITERAL_NEGATED;
                }
            }

            ++selected_count;
        }

        SNE_SAFE_FREE(covered);
        SNE_SAFE_FREE(selected);
    }

    sne_boolean_expression_destroy(out_expression);
    *out_expression = result;
    status = SNE_OK;

cleanup:
    sne_qm_destroy_list(&current);
    sne_qm_destroy_list(&next);
    sne_qm_destroy_list(&primes);

    if (status != SNE_OK) {
        sne_boolean_expression_destroy(&result);
    }

    return status;
}
