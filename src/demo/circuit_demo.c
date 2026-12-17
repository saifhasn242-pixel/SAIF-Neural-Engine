/**
 * @file circuit_demo.c
 * @brief Gate 4 practical interface.
 *
 * Builds a half adder as a circuit DAG, validates its structure,
 * extracts the truth table of both outputs, and prints the canonical
 * and the simplified SOP expression of the sum output.
 *
 * This file is a standalone program: it is not part of the engine
 * build (the Makefile SRC wildcard does not cover src/demo/).
 */

#include "core/sne_error.h"
#include "engineering/boolean_expression.h"
#include "engineering/boolean_simplification.h"
#include "engineering/circuit.h"
#include "engineering/circuit_verify.h"
#include "engineering/truth_table.h"

#include <stdio.h>

#define DEMO_NUM_INPUTS 2U

static const char *const g_names[DEMO_NUM_INPUTS] = { "a", "b" };

static int report(const char *step, SneStatus status)
{
    if (status == SNE_OK) {
        return 0;
    }
    (void)fprintf(stderr, "[FAIL] %s: %s\n", step, sne_status_to_string(status));
    return 1;
}

static void print_term(const SneBooleanExpression *expr, size_t term)
{
    size_t i;
    size_t printed = 0U;

    for (i = 0U; i < expr->num_inputs; ++i) {
        SneBooleanLiteral literal = expr->literals[(term * expr->num_inputs) + i];

        if (literal == SNE_BOOLEAN_LITERAL_DONT_CARE) {
            continue;
        }
        if (printed > 0U) {
            (void)fputs(" & ", stdout);
        }
        if (literal == SNE_BOOLEAN_LITERAL_NEGATED) {
            (void)printf("~%s", g_names[i]);
        } else {
            (void)printf("%s", g_names[i]);
        }
        ++printed;
    }
    if (printed == 0U) {
        (void)fputs("1", stdout);
    }
}

static void print_sop(const SneBooleanExpression *expr)
{
    size_t term;

    if (expr->num_terms == 0U) {
        (void)fputs("0", stdout);
        return;
    }
    for (term = 0U; term < expr->num_terms; ++term) {
        if (term > 0U) {
            (void)fputs(" | ", stdout);
        }
        (void)fputs("(", stdout);
        print_term(expr, term);
        (void)fputs(")", stdout);
    }
}

static void print_row(
    const SneTruthTable *sum_table,
    const SneTruthTable *carry_table,
    size_t row
)
{
    SneLogicLevel a_level = SNE_LOGIC_LOW;
    SneLogicLevel b_level = SNE_LOGIC_LOW;
    SneLogicLevel sum_level = SNE_LOGIC_LOW;
    SneLogicLevel carry_level = SNE_LOGIC_LOW;

    (void)sne_truth_table_get_input(sum_table, row, 0U, &a_level);
    (void)sne_truth_table_get_input(sum_table, row, 1U, &b_level);
    (void)sne_truth_table_get_output(sum_table, row, &sum_level);
    (void)sne_truth_table_get_output(carry_table, row, &carry_level);

    (void)printf(
        "   %d   %d  |   %d     %d\n",
        (int)a_level,
        (int)b_level,
        (int)sum_level,
        (int)carry_level
    );
}

int main(void)
{
    SneCircuit *circuit = NULL;
    SneCircuitNode *node_a = NULL;
    SneCircuitNode *node_b = NULL;
    SneCircuitNode *node_sum = NULL;
    SneCircuitNode *node_carry = NULL;
    SneTruthTable sum_table = { 0 };
    SneTruthTable carry_table = { 0 };
    SneBooleanExpression canonical = { 0 };
    SneBooleanExpression simplified = { 0 };
    size_t input_ids[DEMO_NUM_INPUTS];
    SneStatus status;
    size_t row;
    int exit_code = 1;

    (void)printf("=== SAIF Neural Engine - Gate 4 circuit demo ===\n\n");

    circuit = sne_circuit_create("half_adder");
    if (circuit == NULL) {
        (void)fprintf(stderr, "[FAIL] create circuit: out of memory\n");
        return 1;
    }

    status = sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "a", &node_a);
    if (report("add input a", status) != 0) {
        goto cleanup;
    }
    status = sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "b", &node_b);
    if (report("add input b", status) != 0) {
        goto cleanup;
    }
    status = sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_XOR, "sum", &node_sum);
    if (report("add xor sum", status) != 0) {
        goto cleanup;
    }
    status = sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_AND, "carry", &node_carry);
    if (report("add and carry", status) != 0) {
        goto cleanup;
    }

    status = sne_circuit_add_edge(circuit, node_a->id, 0U, node_sum->id, 0U);
    if (report("edge a -> sum", status) != 0) {
        goto cleanup;
    }
    status = sne_circuit_add_edge(circuit, node_b->id, 0U, node_sum->id, 1U);
    if (report("edge b -> sum", status) != 0) {
        goto cleanup;
    }
    status = sne_circuit_add_edge(circuit, node_a->id, 0U, node_carry->id, 0U);
    if (report("edge a -> carry", status) != 0) {
        goto cleanup;
    }
    status = sne_circuit_add_edge(circuit, node_b->id, 0U, node_carry->id, 1U);
    if (report("edge b -> carry", status) != 0) {
        goto cleanup;
    }

    status = sne_circuit_verify_structure(circuit);
    if (report("verify structure", status) != 0) {
        goto cleanup;
    }

    (void)printf("circuit: %s\n", circuit->name);
    (void)printf("live nodes: %lu\n", (unsigned long)sne_circuit_node_count(circuit));
    (void)printf("structure: valid (no cycle, every gate input driven)\n\n");

    input_ids[0] = node_a->id;
    input_ids[1] = node_b->id;

    status = sne_circuit_to_truth_table(
        circuit, input_ids, DEMO_NUM_INPUTS, node_sum->id, &sum_table
    );
    if (report("extract sum table", status) != 0) {
        goto cleanup;
    }
    status = sne_circuit_to_truth_table(
        circuit, input_ids, DEMO_NUM_INPUTS, node_carry->id, &carry_table
    );
    if (report("extract carry table", status) != 0) {
        goto cleanup;
    }

    (void)printf("truth table (a is the most significant column)\n");
    (void)printf("   a   b  | sum   carry\n");
    (void)printf("  -------+------------\n");
    for (row = 0U; row < sum_table.num_rows; ++row) {
        print_row(&sum_table, &carry_table, row);
    }
    (void)printf("\n");

    status = sne_boolean_expression_generate(&sum_table, SNE_BOOLEAN_SOP, &canonical);
    if (report("canonical SOP", status) != 0) {
        goto cleanup;
    }
    status = sne_boolean_simplify_sop(&sum_table, &simplified);
    if (report("simplified SOP", status) != 0) {
        goto cleanup;
    }

    (void)printf("sum, canonical SOP : ");
    print_sop(&canonical);
    (void)printf("\n");
    (void)printf("sum, simplified SOP: ");
    print_sop(&simplified);
    (void)printf("\n");

    exit_code = 0;

cleanup:
    sne_boolean_expression_destroy(&canonical);
    sne_boolean_expression_destroy(&simplified);
    sne_truth_table_destroy(&sum_table);
    sne_truth_table_destroy(&carry_table);
    sne_circuit_destroy(circuit);

    if (exit_code == 0) {
        (void)printf("\n=== demo finished ===\n");
    }
    return exit_code;
}