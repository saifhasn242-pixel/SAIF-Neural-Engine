#include "engineering/circuit_sim.h"
#include <stdio.h>
#include <stdlib.h>

static int tests_passed = 0;

static void check(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "[FAIL] %s\n", message);
        exit(EXIT_FAILURE);
    }
    printf("[PASS] %s\n", message);
    ++tests_passed;
}

static void test_init_and_destroy(void) {
    SneCircuit *circuit = sne_circuit_create("empty");
    SneCircuitSim sim = {0};
    uint8_t value = 0U;

    check(sne_circuit_sim_init(NULL, circuit) == SNE_ERR_NULL_PTR,
          "init: rejects a NULL sim");
    check(sne_circuit_sim_init(&sim, NULL) == SNE_ERR_NULL_PTR,
          "init: rejects a NULL circuit");

    check(sne_circuit_sim_init(&sim, circuit) == SNE_OK,
          "init: accepts an empty circuit");
    check(sne_circuit_sim_node_count(&sim) == 0U,
          "init: empty circuit has an empty order");
    check(sne_circuit_sim_get_value(&sim, 0U, &value) == SNE_ERR_OUT_OF_RANGE,
          "init: empty circuit has no readable node");

    sne_circuit_sim_destroy(&sim);
    check(sim.circuit == NULL && sim.order == NULL && sim.values == NULL &&
          sim.num_order == 0U && sim.num_slots == 0U,
          "destroy: resets every field");

    sne_circuit_sim_destroy(&sim);
    sne_circuit_sim_destroy(NULL);
    check(1, "destroy: double destroy and destroy(NULL) are safe");

    check(sne_circuit_sim_node_count(NULL) == 0U,
          "node_count: NULL sim returns 0");
    check(sne_circuit_sim_evaluate(NULL) == SNE_ERR_NULL_PTR,
          "evaluate: rejects a NULL sim");
    check(sne_circuit_sim_set_input(NULL, 0U, 1U) == SNE_ERR_NULL_PTR,
          "set_input: rejects a NULL sim");
    check(sne_circuit_sim_get_value(NULL, 0U, &value) == SNE_ERR_NULL_PTR,
          "get_value: rejects a NULL sim");

    sne_circuit_destroy(circuit);
}

static void test_unprepared_simulation(void) {
    SneCircuitSim sim = {0};
    uint8_t value = 0U;

    check(sne_circuit_sim_evaluate(&sim) == SNE_ERR_INVALID_FORMAT,
          "evaluate: rejects an unprepared simulation");
    check(sne_circuit_sim_set_input(&sim, 0U, 1U) == SNE_ERR_INVALID_FORMAT,
          "set_input: rejects an unprepared simulation");
    check(sne_circuit_sim_get_value(&sim, 0U, &value) == SNE_ERR_INVALID_FORMAT,
          "get_value: rejects an unprepared simulation");
}

static void test_not_chain(void) {
    SneCircuit *circuit = sne_circuit_create("not_chain");
    SneCircuitSim sim = {0};
    uint8_t value = 0U;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "a", NULL) == SNE_OK,
          "not_chain: INPUT added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_NOT, "n1", NULL) == SNE_OK,
          "not_chain: first NOT added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_NOT, "n2", NULL) == SNE_OK,
          "not_chain: second NOT added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_OUTPUT, "y", NULL) == SNE_OK,
          "not_chain: OUTPUT added");

    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK, "not_chain: edge 0 -> 1");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 2U, 0U) == SNE_OK, "not_chain: edge 1 -> 2");
    check(sne_circuit_add_edge(circuit, 2U, 0U, 3U, 0U) == SNE_OK, "not_chain: edge 2 -> 3");

    check(sne_circuit_sim_init(&sim, circuit) == SNE_OK, "not_chain: simulation prepared");
    check(sne_circuit_sim_node_count(&sim) == 4U, "not_chain: order holds 4 nodes");

    check(sne_circuit_sim_set_input(&sim, 0U, 0U) == SNE_OK, "not_chain: drive input LOW");
    check(sne_circuit_sim_evaluate(&sim) == SNE_OK, "not_chain: evaluate with input LOW");
    check(sne_circuit_sim_get_value(&sim, 3U, &value) == SNE_OK && value == 0U,
          "not_chain: LOW passes through two NOTs as LOW");

    check(sne_circuit_sim_set_input(&sim, 0U, 1U) == SNE_OK, "not_chain: drive input HIGH");
    check(sne_circuit_sim_evaluate(&sim) == SNE_OK, "not_chain: evaluate with input HIGH");
    check(sne_circuit_sim_get_value(&sim, 3U, &value) == SNE_OK && value == 1U,
          "not_chain: HIGH passes through two NOTs as HIGH");

    check(sne_circuit_sim_evaluate(&sim) == SNE_OK, "not_chain: evaluate is repeatable");
    check(sne_circuit_sim_get_value(&sim, 3U, &value) == SNE_OK && value == 1U,
          "not_chain: repeated evaluate keeps the value");

    sne_circuit_sim_destroy(&sim);
    sne_circuit_destroy(circuit);
}

static void test_half_adder(void) {
    SneCircuit *circuit = sne_circuit_create("half_adder");
    SneCircuitSim sim = {0};
    size_t a = 0U;
    size_t b = 0U;
    size_t sum = 0U;
    size_t carry = 0U;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "a", NULL) == SNE_OK,
          "half_adder: INPUT a added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "b", NULL) == SNE_OK,
          "half_adder: INPUT b added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_XOR, "xor1", NULL) == SNE_OK,
          "half_adder: XOR added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_AND, "and1", NULL) == SNE_OK,
          "half_adder: AND added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_OUTPUT, "sum", NULL) == SNE_OK,
          "half_adder: OUTPUT sum added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_OUTPUT, "carry", NULL) == SNE_OK,
          "half_adder: OUTPUT carry added");

    a = 0U;
    b = 1U;
    sum = 4U;
    carry = 5U;

    check(sne_circuit_add_edge(circuit, a, 0U, 2U, 0U) == SNE_OK, "half_adder: a -> XOR");
    check(sne_circuit_add_edge(circuit, b, 0U, 2U, 1U) == SNE_OK, "half_adder: b -> XOR");
    check(sne_circuit_add_edge(circuit, a, 0U, 3U, 0U) == SNE_OK, "half_adder: a -> AND");
    check(sne_circuit_add_edge(circuit, b, 0U, 3U, 1U) == SNE_OK, "half_adder: b -> AND");
    check(sne_circuit_add_edge(circuit, 2U, 0U, sum, 0U) == SNE_OK, "half_adder: XOR -> sum");
    check(sne_circuit_add_edge(circuit, 3U, 0U, carry, 0U) == SNE_OK, "half_adder: AND -> carry");

    check(sne_circuit_sim_init(&sim, circuit) == SNE_OK, "half_adder: simulation prepared");

    {
        static const uint8_t expected_sum[4] = {0U, 1U, 1U, 0U};
        static const uint8_t expected_carry[4] = {0U, 0U, 0U, 1U};
        size_t row = 0U;
        int all_ok = 1;

        for (row = 0U; row < 4U; ++row) {
            const uint8_t av = (uint8_t)((row >> 1U) & 1U);
            const uint8_t bv = (uint8_t)(row & 1U);
            uint8_t s = 0U;
            uint8_t c = 0U;

            if (sne_circuit_sim_set_input(&sim, a, av) != SNE_OK ||
                sne_circuit_sim_set_input(&sim, b, bv) != SNE_OK ||
                sne_circuit_sim_evaluate(&sim) != SNE_OK ||
                sne_circuit_sim_get_value(&sim, sum, &s) != SNE_OK ||
                sne_circuit_sim_get_value(&sim, carry, &c) != SNE_OK ||
                s != expected_sum[row] || c != expected_carry[row]) {
                all_ok = 0;
                break;
            }
        }

        check(all_ok, "half_adder: all 4 input combinations match sum and carry");
    }

    sne_circuit_sim_destroy(&sim);
    sne_circuit_destroy(circuit);
}

static void test_gate_kinds(void) {
    SneCircuit *circuit = sne_circuit_create("gates");
    SneCircuitSim sim = {0};
    uint8_t value = 0U;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "a", NULL) == SNE_OK, "gates: INPUT a");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "b", NULL) == SNE_OK, "gates: INPUT b");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_NAND, "nand1", NULL) == SNE_OK, "gates: NAND");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_NOR, "nor1", NULL) == SNE_OK, "gates: NOR");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_XNOR, "xnor1", NULL) == SNE_OK, "gates: XNOR");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_BUFFER, "buf1", NULL) == SNE_OK, "gates: BUFFER");

    check(sne_circuit_add_edge(circuit, 0U, 0U, 2U, 0U) == SNE_OK, "gates: a -> NAND");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 2U, 1U) == SNE_OK, "gates: b -> NAND");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 3U, 0U) == SNE_OK, "gates: a -> NOR");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 3U, 1U) == SNE_OK, "gates: b -> NOR");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 4U, 0U) == SNE_OK, "gates: a -> XNOR");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 4U, 1U) == SNE_OK, "gates: b -> XNOR");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 5U, 0U) == SNE_OK, "gates: b -> BUFFER");

    check(sne_circuit_sim_init(&sim, circuit) == SNE_OK, "gates: simulation prepared");

    check(sne_circuit_sim_set_input(&sim, 0U, 1U) == SNE_OK, "gates: a HIGH");
    check(sne_circuit_sim_set_input(&sim, 1U, 1U) == SNE_OK, "gates: b HIGH");
    check(sne_circuit_sim_evaluate(&sim) == SNE_OK, "gates: evaluate 1,1");
    check(sne_circuit_sim_get_value(&sim, 2U, &value) == SNE_OK && value == 0U,
          "gates: NAND(1,1) is 0");
    check(sne_circuit_sim_get_value(&sim, 3U, &value) == SNE_OK && value == 0U,
          "gates: NOR(1,1) is 0");
    check(sne_circuit_sim_get_value(&sim, 4U, &value) == SNE_OK && value == 1U,
          "gates: XNOR(1,1) is 1");
    check(sne_circuit_sim_get_value(&sim, 5U, &value) == SNE_OK && value == 1U,
          "gates: BUFFER(1) is 1");

    check(sne_circuit_sim_set_input(&sim, 0U, 1U) == SNE_OK, "gates: a HIGH again");
    check(sne_circuit_sim_set_input(&sim, 1U, 0U) == SNE_OK, "gates: b LOW");
    check(sne_circuit_sim_evaluate(&sim) == SNE_OK, "gates: evaluate 1,0");
    check(sne_circuit_sim_get_value(&sim, 2U, &value) == SNE_OK && value == 1U,
          "gates: NAND(1,0) is 1");
    check(sne_circuit_sim_get_value(&sim, 3U, &value) == SNE_OK && value == 0U,
          "gates: NOR(1,0) is 0");
    check(sne_circuit_sim_get_value(&sim, 4U, &value) == SNE_OK && value == 0U,
          "gates: XNOR(1,0) is 0");
    check(sne_circuit_sim_get_value(&sim, 5U, &value) == SNE_OK && value == 0U,
          "gates: BUFFER(0) is 0");

    sne_circuit_sim_destroy(&sim);
    sne_circuit_destroy(circuit);
}

static void test_constant_node(void) {
    SneCircuit *circuit = sne_circuit_create("constant");
    SneCircuitSim sim = {0};
    uint8_t value = 0U;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_CONSTANT, "one", NULL) == SNE_OK,
          "constant: CONSTANT node added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_NOT, "not1", NULL) == SNE_OK,
          "constant: NOT node added");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK,
          "constant: CONSTANT -> NOT");

    check(sne_circuit_sim_init(&sim, circuit) == SNE_OK, "constant: simulation prepared");
    check(sne_circuit_sim_set_input(&sim, 0U, 1U) == SNE_OK,
          "constant: CONSTANT accepts a driven value");
    check(sne_circuit_sim_evaluate(&sim) == SNE_OK, "constant: evaluate");
    check(sne_circuit_sim_get_value(&sim, 0U, &value) == SNE_OK && value == 1U,
          "constant: CONSTANT reads back 1");
    check(sne_circuit_sim_get_value(&sim, 1U, &value) == SNE_OK && value == 0U,
          "constant: NOT of 1 is 0");

    sne_circuit_sim_destroy(&sim);
    sne_circuit_destroy(circuit);
}

static void test_cycle_detection(void) {
    SneCircuit *circuit = sne_circuit_create("cycle");
    SneCircuitSim sim = {0};

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_BUFFER, "b0", NULL) == SNE_OK,
          "cycle: first BUFFER added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_BUFFER, "b1", NULL) == SNE_OK,
          "cycle: second BUFFER added");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK, "cycle: edge 0 -> 1");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 0U, 0U) == SNE_OK, "cycle: edge 1 -> 0 closes the loop");

    check(sne_circuit_sim_init(&sim, circuit) == SNE_ERR_LOGIC_CYCLE,
          "cycle: init rejects a cyclic circuit");
    check(sim.circuit == NULL && sim.order == NULL && sim.values == NULL,
          "cycle: a failed init leaves no allocation");

    sne_circuit_sim_destroy(&sim);
    sne_circuit_destroy(circuit);
}

static void test_invalid_arguments(void) {
    SneCircuit *circuit = sne_circuit_create("invalid");
    SneCircuitSim sim = {0};
    uint8_t value = 0U;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "a", NULL) == SNE_OK, "invalid: INPUT added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_AND, "and1", NULL) == SNE_OK, "invalid: AND added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_OUTPUT, "y", NULL) == SNE_OK, "invalid: OUTPUT added");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK, "invalid: only one AND input driven");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 2U, 0U) == SNE_OK, "invalid: AND -> OUTPUT");

    check(sne_circuit_sim_init(&sim, circuit) == SNE_OK, "invalid: simulation prepared");

    check(sne_circuit_sim_set_input(&sim, 1U, 1U) == SNE_ERR_INVALID_ARG,
          "set_input: rejects a non-input node");
    check(sne_circuit_sim_set_input(&sim, 0U, 2U) == SNE_ERR_INVALID_ARG,
          "set_input: rejects a value above 1");
    check(sne_circuit_sim_set_input(&sim, 9U, 1U) == SNE_ERR_OUT_OF_RANGE,
          "set_input: rejects an out-of-range id");
    check(sne_circuit_sim_get_value(&sim, 9U, &value) == SNE_ERR_OUT_OF_RANGE,
          "get_value: rejects an out-of-range id");
    check(sne_circuit_sim_get_value(&sim, 0U, NULL) == SNE_ERR_NULL_PTR,
          "get_value: rejects a NULL output pointer");

    check(sne_circuit_sim_set_input(&sim, 0U, 1U) == SNE_OK, "invalid: input driven HIGH");
    check(sne_circuit_sim_evaluate(&sim) == SNE_ERR_INVALID_ARG,
          "evaluate: rejects a gate with an undriven input port");

    sne_circuit_sim_destroy(&sim);
    sne_circuit_destroy(circuit);
}

static void test_removed_node(void) {
    SneCircuit *circuit = sne_circuit_create("removed");
    SneCircuitSim sim = {0};
    uint8_t value = 0U;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "a", NULL) == SNE_OK, "removed: INPUT added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_BUFFER, "buf", NULL) == SNE_OK, "removed: BUFFER added");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_OUTPUT, "y", NULL) == SNE_OK, "removed: OUTPUT added");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK, "removed: a -> BUFFER");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 2U, 0U) == SNE_OK, "removed: BUFFER -> OUTPUT");
    check(sne_circuit_remove_node(circuit, 1U) == SNE_OK, "removed: middle node removed");

    check(sne_circuit_sim_init(&sim, circuit) == SNE_OK, "removed: simulation prepared after removal");
    check(sne_circuit_sim_node_count(&sim) == 2U, "removed: order holds only live nodes");
    check(sne_circuit_sim_get_value(&sim, 1U, &value) == SNE_ERR_INVALID_ARG,
          "removed: a removed slot is not readable");
    check(sne_circuit_sim_set_input(&sim, 0U, 1U) == SNE_OK, "removed: surviving input driven");
    check(sne_circuit_sim_evaluate(&sim) == SNE_ERR_INVALID_ARG,
          "removed: OUTPUT with no driver is rejected");

    sne_circuit_sim_destroy(&sim);
    sne_circuit_destroy(circuit);
}

static void test_deep_chain(void) {
    SneCircuit *circuit = sne_circuit_create("deep");
    SneCircuitSim sim = {0};
    uint8_t value = 0U;
    size_t i = 0U;
    int build_ok = 1;

    if (sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "a", NULL) != SNE_OK) {
        build_ok = 0;
    }

    for (i = 0U; build_ok && i < 64U; ++i) {
        if (sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_NOT, NULL, NULL) != SNE_OK) {
            build_ok = 0;
        }
    }

    for (i = 0U; build_ok && i < 64U; ++i) {
        if (sne_circuit_add_edge(circuit, i, 0U, i + 1U, 0U) != SNE_OK) {
            build_ok = 0;
        }
    }

    check(build_ok, "deep: 64 chained NOT nodes built");
    check(sne_circuit_sim_init(&sim, circuit) == SNE_OK, "deep: simulation prepared");
    check(sne_circuit_sim_node_count(&sim) == 65U, "deep: order holds 65 nodes");

    check(sne_circuit_sim_set_input(&sim, 0U, 1U) == SNE_OK, "deep: input HIGH");
    check(sne_circuit_sim_evaluate(&sim) == SNE_OK, "deep: evaluate");
    check(sne_circuit_sim_get_value(&sim, 64U, &value) == SNE_OK && value == 1U,
          "deep: 64 inversions of HIGH give HIGH");

    sne_circuit_sim_destroy(&sim);
    sne_circuit_destroy(circuit);
}

int main(void) {
    printf("=== Running Circuit Simulation Unit Tests ===\n");
    test_init_and_destroy();
    test_unprepared_simulation();
    test_not_chain();
    test_half_adder();
    test_gate_kinds();
    test_constant_node();
    test_cycle_detection();
    test_invalid_arguments();
    test_removed_node();
    test_deep_chain();
    printf("=== All Circuit Simulation Tests PASSED (%d/%d) ===\n", tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
