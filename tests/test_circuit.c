#include "engineering/circuit.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int tests_passed = 0;

static void check(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "[FAIL] %s\n", message);
        exit(EXIT_FAILURE);
    }
    printf("[PASS] %s\n", message);
    ++tests_passed;
}

static void test_create_and_destroy(void) {
    SneCircuit *circuit = sne_circuit_create("half_adder");
    SneCircuit *unnamed = NULL;

    check(circuit != NULL, "create: returns a circuit");
    check(circuit != NULL && circuit->name != NULL &&
          strcmp(circuit->name, "half_adder") == 0,
          "create: copies the circuit name");
    check(circuit != NULL && circuit->nodes == NULL && circuit->num_slots == 0U &&
          circuit->capacity == 0U,
          "create: starts with no node slots");
    check(sne_circuit_node_count(circuit) == 0U, "create: live node count is zero");

    sne_circuit_destroy(circuit);

    unnamed = sne_circuit_create(NULL);
    check(unnamed != NULL && unnamed->name == NULL, "create: accepts a NULL name");
    sne_circuit_destroy(unnamed);

    sne_circuit_destroy(NULL);
    check(1, "destroy: destroy(NULL) is safe");
}

static void test_add_nodes(void) {
    SneCircuit *circuit = sne_circuit_create("nodes");
    SneCircuitNode *a = NULL;
    SneCircuitNode *b = NULL;
    SneCircuitNode *c = NULL;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "a", &a) == SNE_OK,
          "add_node: adds an INPUT node");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_AND, "and1", &b) == SNE_OK,
          "add_node: adds an AND node");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_OUTPUT, NULL, &c) == SNE_OK,
          "add_node: accepts a NULL node name");

    check(a != NULL && a->id == 0U && a->type == SNE_CIRCUIT_NODE_INPUT,
          "add_node: first node gets id 0 and keeps its type");
    check(b != NULL && b->id == 1U && b->type == SNE_CIRCUIT_NODE_AND,
          "add_node: second node gets id 1");
    check(c != NULL && c->id == 2U && c->name == NULL,
          "add_node: unnamed node has a NULL name");
    check(a != NULL && a->name != NULL && strcmp(a->name, "a") == 0,
          "add_node: copies the node name");
    check(a != NULL && a->num_inputs == 0U && a->num_outputs == 0U,
          "add_node: a new node has no edges");
    check(sne_circuit_node_count(circuit) == 3U, "add_node: live node count is 3");
    check(sne_circuit_get_node(circuit, 1U) == b, "get_node: returns the node by id");
    check(sne_circuit_get_node(circuit, 3U) == NULL,
          "get_node: out-of-range id returns NULL");
    check(sne_circuit_get_node(NULL, 0U) == NULL, "get_node: NULL circuit returns NULL");
    check(sne_circuit_node_count(NULL) == 0U, "node_count: NULL circuit returns 0");

    sne_circuit_destroy(circuit);
}

static void test_add_edge(void) {
    SneCircuit *circuit = sne_circuit_create("edge");
    SneCircuitNode *in = NULL;
    SneCircuitNode *gate = NULL;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "in", &in) == SNE_OK,
          "add_edge: INPUT node created");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_NOT, "not1", &gate) == SNE_OK,
          "add_edge: NOT node created");

    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK,
          "add_edge: connects two nodes");
    check(in != NULL && in->num_outputs == 1U && gate != NULL && gate->num_inputs == 1U,
          "add_edge: updates both edge lists");
    check(in != NULL && in->outputs[0].from_node == 0U && in->outputs[0].from_port == 0U &&
          in->outputs[0].to_node == 1U && in->outputs[0].to_port == 0U,
          "add_edge: stores the edge endpoints");
    check(gate != NULL && gate->inputs[0].from_node == 0U && gate->inputs[0].to_port == 0U,
          "add_edge: mirrors the edge in the destination input list");

    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_ERR_INVALID_ARG,
          "add_edge: rejects a second edge driving the same input port");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 1U, 1U) == SNE_ERR_INVALID_ARG,
          "add_edge: rejects a self-loop");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 5U, 0U) == SNE_ERR_OUT_OF_RANGE,
          "add_edge: rejects an out-of-range destination id");
    check(sne_circuit_add_edge(circuit, 9U, 0U, 1U, 0U) == SNE_ERR_OUT_OF_RANGE,
          "add_edge: rejects an out-of-range source id");
    check(sne_circuit_add_edge(NULL, 0U, 0U, 1U, 0U) == SNE_ERR_NULL_PTR,
          "add_edge: rejects a NULL circuit");

    sne_circuit_destroy(circuit);
}

static void test_remove_edge(void) {
    SneCircuit *circuit = sne_circuit_create("remove_edge");
    SneCircuitNode *in = NULL;
    SneCircuitNode *gate = NULL;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "in", &in) == SNE_OK,
          "remove_edge: INPUT node created");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_BUFFER, "buf", &gate) == SNE_OK,
          "remove_edge: BUFFER node created");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK,
          "remove_edge: edge added");

    check(sne_circuit_remove_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK,
          "remove_edge: removes an existing edge");
    check(in != NULL && in->num_outputs == 0U && gate != NULL && gate->num_inputs == 0U,
          "remove_edge: clears both edge lists");
    check(sne_circuit_remove_edge(circuit, 0U, 0U, 1U, 0U) == SNE_ERR_INVALID_ARG,
          "remove_edge: rejects a missing edge");
    check(sne_circuit_remove_edge(circuit, 0U, 0U, 7U, 0U) == SNE_ERR_OUT_OF_RANGE,
          "remove_edge: rejects an out-of-range destination id");
    check(sne_circuit_remove_edge(NULL, 0U, 0U, 1U, 0U) == SNE_ERR_NULL_PTR,
          "remove_edge: rejects a NULL circuit");

    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK,
          "remove_edge: the freed port can be driven again");

    sne_circuit_destroy(circuit);
}

static void test_remove_node(void) {
    SneCircuit *circuit = sne_circuit_create("remove_node");
    SneCircuitNode *in = NULL;
    SneCircuitNode *gate = NULL;
    SneCircuitNode *out = NULL;
    SneCircuitNode *fresh = NULL;

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_INPUT, "in", &in) == SNE_OK,
          "remove_node: INPUT node created");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_AND, "and1", &gate) == SNE_OK,
          "remove_node: AND node created");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_OUTPUT, "out", &out) == SNE_OK,
          "remove_node: OUTPUT node created");
    check(sne_circuit_add_edge(circuit, 0U, 0U, 1U, 0U) == SNE_OK,
          "remove_node: edge 0 -> 1 added");
    check(sne_circuit_add_edge(circuit, 1U, 0U, 2U, 0U) == SNE_OK,
          "remove_node: edge 1 -> 2 added");

    check(sne_circuit_remove_node(circuit, 1U) == SNE_OK,
          "remove_node: removes the middle node");
    check(in != NULL && in->num_outputs == 0U,
          "remove_node: detaches the edge from the source node");
    check(out != NULL && out->num_inputs == 0U,
          "remove_node: detaches the edge from the destination node");
    check(sne_circuit_node_count(circuit) == 2U, "remove_node: live node count drops to 2");
    check(sne_circuit_get_node(circuit, 1U) == NULL, "remove_node: the slot is cleared");
    check(sne_circuit_remove_node(circuit, 1U) == SNE_ERR_INVALID_ARG,
          "remove_node: removing the same node twice is rejected");
    check(sne_circuit_remove_node(circuit, 99U) == SNE_ERR_OUT_OF_RANGE,
          "remove_node: rejects an out-of-range id");
    check(sne_circuit_remove_node(NULL, 0U) == SNE_ERR_NULL_PTR,
          "remove_node: rejects a NULL circuit");

    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_XOR, "xor1", &fresh) == SNE_OK,
          "remove_node: a new node can still be added");
    check(fresh != NULL && fresh->id == 3U, "remove_node: node ids are not reused");
    check(sne_circuit_node_count(circuit) == 3U, "remove_node: live node count is 3 again");

    sne_circuit_destroy(circuit);
}

static void test_invalid_arguments(void) {
    SneCircuit *circuit = sne_circuit_create("invalid");
    SneCircuitNode *node = NULL;

    check(sne_circuit_add_node(NULL, SNE_CIRCUIT_NODE_INPUT, "x", &node) == SNE_ERR_NULL_PTR,
          "add_node: rejects a NULL circuit");
    check(sne_circuit_add_node(circuit, (SneCircuitNodeType)99, "x", &node) == SNE_ERR_INVALID_ARG,
          "add_node: rejects an unknown node type");
    check(node == NULL, "add_node: clears out_node on failure");
    check(sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_CONSTANT, "k", NULL) == SNE_OK,
          "add_node: accepts a NULL out_node");
    check(sne_circuit_get_node(circuit, 0U) != NULL &&
          sne_circuit_get_node(circuit, 0U)->constant_value == 0U,
          "add_node: a CONSTANT node starts at value 0");

    sne_circuit_destroy(circuit);
}

static void test_growth(void) {
    SneCircuit *circuit = sne_circuit_create("growth");
    size_t i = 0U;
    int ids_ok = 1;
    int links_ok = 1;

    for (i = 0U; i < 100U; ++i) {
        SneCircuitNode *node = NULL;

        if (sne_circuit_add_node(circuit, SNE_CIRCUIT_NODE_BUFFER, NULL, &node) != SNE_OK) {
            ids_ok = 0;
            break;
        }
        if (node == NULL || node->id != i) {
            ids_ok = 0;
            break;
        }
    }

    check(ids_ok, "growth: 100 nodes keep sequential ids across reallocation");
    check(sne_circuit_node_count(circuit) == 100U, "growth: live node count is 100");

    for (i = 0U; (i + 1U) < 100U; ++i) {
        if (sne_circuit_add_edge(circuit, i, 0U, i + 1U, 0U) != SNE_OK) {
            links_ok = 0;
            break;
        }
    }

    check(links_ok, "growth: 99 edges added across growing edge arrays");
    check(sne_circuit_get_node(circuit, 0U) != NULL &&
          sne_circuit_get_node(circuit, 0U)->num_outputs == 1U,
          "growth: the first node still holds its single output edge");
    check(sne_circuit_get_node(circuit, 99U) != NULL &&
          sne_circuit_get_node(circuit, 99U)->num_inputs == 1U,
          "growth: the last node still holds its single input edge");

    sne_circuit_destroy(circuit);
}

int main(void) {
    printf("=== Running Circuit Unit Tests ===\n");
    test_create_and_destroy();
    test_add_nodes();
    test_add_edge();
    test_remove_edge();
    test_remove_node();
    test_invalid_arguments();
    test_growth();
    printf("=== All Circuit Tests PASSED (%d/%d) ===\n", tests_passed, tests_passed);
    return EXIT_SUCCESS;
}
