#include <stdio.h>
#include <stddef.h>
#include <stdint.h>

#include "core/sne_core.h"
#include "engineering/circuit.h"
#include "engineering/circuit_verify.h"

#define LO SNE_LOGIC_LOW
#define HI SNE_LOGIC_HIGH

static int g_total = 0;
static int g_failed = 0;

static void check(int cond, const char *msg) {
    ++g_total;
    if (cond) {
        printf("[PASS] %s\n", msg);
    } else {
        ++g_failed;
        printf("[FAIL] %s\n", msg);
    }
}

static size_t add(SneCircuit *c, SneCircuitNodeType type) {
    SneCircuitNode *n = NULL;
    SneStatus s = sne_circuit_add_node(c, type, NULL, &n);

    check(s == SNE_OK && n != NULL, "helper: node added");
    return (n != NULL) ? n->id : 0U;
}

static void wire(SneCircuit *c, size_t from, size_t to, uint8_t port) {
    SneStatus s = sne_circuit_add_edge(c, from, 0U, to, port);

    check(s == SNE_OK, "helper: edge added");
}

typedef struct HalfAdder {
    size_t a;
    size_t b;
    size_t sum;
    size_t carry;
} HalfAdder;

static HalfAdder build_half_adder(SneCircuit *c, SneCircuitNodeType sum_gate) {
    HalfAdder h;
    size_t g = 0U;
    size_t k = 0U;

    h.a = add(c, SNE_CIRCUIT_NODE_INPUT);
    h.b = add(c, SNE_CIRCUIT_NODE_INPUT);
    g = add(c, sum_gate);
    k = add(c, SNE_CIRCUIT_NODE_AND);
    h.sum = add(c, SNE_CIRCUIT_NODE_OUTPUT);
    h.carry = add(c, SNE_CIRCUIT_NODE_OUTPUT);
    wire(c, h.a, g, 0U);
    wire(c, h.b, g, 1U);
    wire(c, h.a, k, 0U);
    wire(c, h.b, k, 1U);
    wire(c, g, h.sum, 0U);
    wire(c, k, h.carry, 0U);
    return h;
}

static SneStatus run_match(
    SneCircuit *c,
    const size_t *ids,
    size_t n,
    size_t out,
    SneLogicLevel *want,
    size_t rows,
    int *m
) {
    SneTruthTable e;

    e.num_inputs = n;
    e.num_rows = rows;
    e.outputs = want;
    return sne_circuit_matches_truth_table(c, ids, n, out, &e, m);
}

static int table_equals(const SneTruthTable *t, const SneLogicLevel *want, size_t rows) {
    size_t r = 0U;
    SneLogicLevel lv = LO;

    if (t->num_rows != rows) {
        return 0;
    }
    for (r = 0U; r < rows; ++r) {
        if (sne_truth_table_get_output(t, r, &lv) != SNE_OK || lv != want[r]) {
            return 0;
        }
    }
    return 1;
}

static void test_half_adder(void) {
    SneCircuit *c = sne_circuit_create("half_adder");
    SneTruthTable t = {0};
    SneLogicLevel want_sum[4] = {LO, HI, HI, LO};
    SneLogicLevel want_carry[4] = {LO, LO, LO, HI};
    HalfAdder h;
    size_t ids[2];
    int m = -1;

    check(c != NULL, "half_adder: circuit created");
    if (c == NULL) {
        return;
    }
    h = build_half_adder(c, SNE_CIRCUIT_NODE_XOR);
    ids[0] = h.a;
    ids[1] = h.b;

    check(sne_circuit_verify_structure(c) == SNE_OK, "half_adder: structure is valid");
    check(sne_circuit_to_truth_table(c, ids, 2U, h.sum, &t) == SNE_OK, "half_adder: sum table extracted");
    check(t.num_inputs == 2U && t.num_rows == 4U, "half_adder: sum table has 2 inputs and 4 rows");
    check(table_equals(&t, want_sum, 4U), "half_adder: sum column is 0110");
    sne_truth_table_destroy(&t);
    check(t.outputs == NULL, "half_adder: destroy clears the table");

    check(sne_circuit_to_truth_table(c, ids, 2U, h.carry, &t) == SNE_OK, "half_adder: carry table extracted");
    check(table_equals(&t, want_carry, 4U), "half_adder: carry column is 0001");
    sne_truth_table_destroy(&t);

    check(run_match(c, ids, 2U, h.sum, want_sum, 4U, &m) == SNE_OK && m == 1, "half_adder: sum matches expected");
    check(run_match(c, ids, 2U, h.carry, want_carry, 4U, &m) == SNE_OK && m == 1, "half_adder: carry matches expected");
    check(run_match(c, ids, 2U, h.carry, want_sum, 4U, &m) == SNE_OK && m == 0, "half_adder: carry does not match the sum table");
    sne_circuit_destroy(c);
}

static void test_faulty(void) {
    SneCircuit *c = sne_circuit_create("faulty");
    SneLogicLevel want_sum[4] = {LO, HI, HI, LO};
    SneLogicLevel want_carry[4] = {LO, LO, LO, HI};
    HalfAdder h;
    size_t ids[2];
    int m = -1;

    check(c != NULL, "faulty: circuit created");
    if (c == NULL) {
        return;
    }
    h = build_half_adder(c, SNE_CIRCUIT_NODE_OR);
    ids[0] = h.a;
    ids[1] = h.b;

    check(run_match(c, ids, 2U, h.sum, want_sum, 4U, &m) == SNE_OK && m == 0, "faulty: OR in place of XOR is detected");
    check(run_match(c, ids, 2U, h.carry, want_carry, 4U, &m) == SNE_OK && m == 1, "faulty: the untouched carry still matches");
    sne_circuit_destroy(c);
}

static void test_input_order(void) {
    SneCircuit *c = sne_circuit_create("order");
    SneLogicLevel want_ab[4] = {LO, LO, HI, LO};
    SneLogicLevel want_ba[4] = {LO, HI, LO, LO};
    size_t a = 0U;
    size_t b = 0U;
    size_t nb = 0U;
    size_t g = 0U;
    size_t o = 0U;
    size_t ids_ab[2];
    size_t ids_ba[2];
    int m = -1;

    check(c != NULL, "order: circuit created");
    if (c == NULL) {
        return;
    }
    a = add(c, SNE_CIRCUIT_NODE_INPUT);
    b = add(c, SNE_CIRCUIT_NODE_INPUT);
    nb = add(c, SNE_CIRCUIT_NODE_NOT);
    g = add(c, SNE_CIRCUIT_NODE_AND);
    o = add(c, SNE_CIRCUIT_NODE_OUTPUT);
    wire(c, b, nb, 0U);
    wire(c, a, g, 0U);
    wire(c, nb, g, 1U);
    wire(c, g, o, 0U);
    ids_ab[0] = a;
    ids_ab[1] = b;
    ids_ba[0] = b;
    ids_ba[1] = a;

    check(run_match(c, ids_ab, 2U, o, want_ab, 4U, &m) == SNE_OK && m == 1, "order: (a,b) matches 0010");
    check(run_match(c, ids_ba, 2U, o, want_ba, 4U, &m) == SNE_OK && m == 1, "order: (b,a) matches 0100");
    check(run_match(c, ids_ab, 2U, o, want_ba, 4U, &m) == SNE_OK && m == 0, "order: (a,b) does not match 0100");
    check(run_match(c, ids_ba, 2U, o, want_ab, 4U, &m) == SNE_OK && m == 0, "order: (b,a) does not match 0010");
    sne_circuit_destroy(c);
}

static void test_cycles(void) {
    SneCircuit *c = sne_circuit_create("cycle2");
    SneCircuit *d = sne_circuit_create("cycle3");
    SneTruthTable t = {0};
    size_t in_id = 0U;
    size_t x = 0U;
    size_t y = 0U;
    size_t z = 0U;
    size_t ids[1];

    check(c != NULL && d != NULL, "cycle: circuits created");
    if (c == NULL || d == NULL) {
        sne_circuit_destroy(c);
        sne_circuit_destroy(d);
        return;
    }

    x = add(c, SNE_CIRCUIT_NODE_BUFFER);
    y = add(c, SNE_CIRCUIT_NODE_BUFFER);
    wire(c, x, y, 0U);
    wire(c, y, x, 0U);
    check(sne_circuit_verify_structure(c) == SNE_ERR_LOGIC_CYCLE, "cycle: length 2 is rejected");

    in_id = add(d, SNE_CIRCUIT_NODE_INPUT);
    x = add(d, SNE_CIRCUIT_NODE_BUFFER);
    y = add(d, SNE_CIRCUIT_NODE_BUFFER);
    z = add(d, SNE_CIRCUIT_NODE_BUFFER);
    wire(d, x, y, 0U);
    wire(d, y, z, 0U);
    wire(d, z, x, 0U);
    check(sne_circuit_verify_structure(d) == SNE_ERR_LOGIC_CYCLE, "cycle: length 3 is rejected");

    ids[0] = in_id;
    check(sne_circuit_to_truth_table(d, ids, 1U, x, &t) == SNE_ERR_LOGIC_CYCLE, "cycle: truth table extraction is rejected");
    check(t.outputs == NULL, "cycle: a failed extraction leaves no allocation");

    sne_circuit_destroy(c);
    sne_circuit_destroy(d);
}

static void test_undriven(void) {
    SneCircuit *c = sne_circuit_create("undriven");
    SneCircuit *e = sne_circuit_create("empty");
    size_t a = 0U;
    size_t g = 0U;
    size_t o = 0U;

    check(c != NULL && e != NULL, "undriven: circuits created");
    if (c == NULL || e == NULL) {
        sne_circuit_destroy(c);
        sne_circuit_destroy(e);
        return;
    }

    a = add(c, SNE_CIRCUIT_NODE_INPUT);
    g = add(c, SNE_CIRCUIT_NODE_AND);
    o = add(c, SNE_CIRCUIT_NODE_OUTPUT);
    wire(c, a, g, 0U);
    wire(c, g, o, 0U);
    check(sne_circuit_verify_structure(c) != SNE_OK, "undriven: AND with one driven input is rejected");
    check(sne_circuit_verify_structure(e) == SNE_OK, "empty: an empty circuit is valid");

    sne_circuit_destroy(c);
    sne_circuit_destroy(e);
}

static void test_invalid(void) {
    SneCircuit *c = sne_circuit_create("invalid");
    SneTruthTable t = {0};
    SneTruthTable shape;
    SneLogicLevel want[4] = {LO, HI, HI, LO};
    HalfAdder h;
    size_t ids[2];
    size_t dup[2];
    size_t bad[2];
    int m = -1;

    check(c != NULL, "invalid: circuit created");
    if (c == NULL) {
        return;
    }
    h = build_half_adder(c, SNE_CIRCUIT_NODE_XOR);
    ids[0] = h.a;
    ids[1] = h.b;
    dup[0] = h.a;
    dup[1] = h.a;
    bad[0] = h.a;
    bad[1] = h.sum;

    check(sne_circuit_verify_structure(NULL) == SNE_ERR_NULL_PTR, "invalid: verify_structure rejects a NULL circuit");
    check(sne_circuit_to_truth_table(NULL, ids, 2U, h.sum, &t) == SNE_ERR_NULL_PTR, "invalid: to_truth_table rejects a NULL circuit");
    check(sne_circuit_to_truth_table(c, NULL, 2U, h.sum, &t) == SNE_ERR_NULL_PTR, "invalid: to_truth_table rejects NULL input ids");
    check(sne_circuit_to_truth_table(c, ids, 2U, h.sum, NULL) == SNE_ERR_NULL_PTR, "invalid: to_truth_table rejects a NULL table");
    check(sne_circuit_to_truth_table(c, ids, 0U, h.sum, &t) == SNE_ERR_INVALID_ARG, "invalid: zero inputs is rejected");
    check(sne_circuit_to_truth_table(c, ids, 1U, h.sum, &t) == SNE_ERR_INVALID_ARG, "invalid: a missing input id is rejected");
    check(sne_circuit_to_truth_table(c, dup, 2U, h.sum, &t) == SNE_ERR_INVALID_ARG, "invalid: a duplicate input id is rejected");
    check(sne_circuit_to_truth_table(c, bad, 2U, h.sum, &t) == SNE_ERR_INVALID_ARG, "invalid: a non-input id is rejected");
    check(sne_circuit_to_truth_table(c, ids, 2U, 999U, &t) == SNE_ERR_INVALID_ARG, "invalid: an unknown output id is rejected");
    check(t.outputs == NULL, "invalid: failures leave no allocation");

    shape.num_inputs = 3U;
    shape.num_rows = 8U;
    shape.outputs = want;
    check(sne_circuit_matches_truth_table(c, ids, 2U, h.sum, NULL, &m) == SNE_ERR_NULL_PTR, "invalid: matches rejects a NULL expected table");
    check(sne_circuit_matches_truth_table(c, ids, 2U, h.sum, &shape, NULL) == SNE_ERR_NULL_PTR, "invalid: matches rejects a NULL out_match");
    check(sne_circuit_matches_truth_table(c, ids, 2U, h.sum, &shape, &m) == SNE_ERR_INVALID_ARG, "invalid: a table of the wrong shape is rejected");
    check(m == 0, "invalid: a rejected comparison reports no match");
    sne_circuit_destroy(c);
}

int main(void) {
    printf("=== Running Circuit Verification Unit Tests ===\n");
    test_half_adder();
    test_faulty();
    test_input_order();
    test_cycles();
    test_undriven();
    test_invalid();

    if (g_failed == 0) {
        printf("=== All Circuit Verification Tests PASSED (%d/%d) ===\n", g_total, g_total);
        return 0;
    }
    printf("=== %d of %d Circuit Verification Tests FAILED ===\n", g_failed, g_total);
    return 1;
}
