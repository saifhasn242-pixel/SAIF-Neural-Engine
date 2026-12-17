#include "engineering/circuit.h"
#include "core/sne_memory.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define SNE_CIRCUIT_INITIAL_NODE_CAPACITY ((size_t)8U)
#define SNE_CIRCUIT_INITIAL_EDGE_CAPACITY ((size_t)4U)

static SneStatus sne_circuit_validate_type(SneCircuitNodeType type) {
    switch (type) {
    case SNE_CIRCUIT_NODE_INPUT:
    case SNE_CIRCUIT_NODE_OUTPUT:
    case SNE_CIRCUIT_NODE_AND:
    case SNE_CIRCUIT_NODE_OR:
    case SNE_CIRCUIT_NODE_NOT:
    case SNE_CIRCUIT_NODE_NAND:
    case SNE_CIRCUIT_NODE_NOR:
    case SNE_CIRCUIT_NODE_XOR:
    case SNE_CIRCUIT_NODE_XNOR:
    case SNE_CIRCUIT_NODE_BUFFER:
    case SNE_CIRCUIT_NODE_CONSTANT:
        return SNE_OK;
    default:
        return SNE_ERR_INVALID_ARG;
    }
}

static char *sne_circuit_strdup(const char *text, SneStatus *out_status) {
    size_t length = 0U;
    char *copy = NULL;
    SneStatus status = SNE_OK;

    if (out_status != NULL) {
        *out_status = SNE_OK;
    }

    if (text == NULL) {
        return NULL;
    }

    length = strlen(text);
    copy = (char *)sne_alloc(length + 1U, sizeof(char), &status);
    if (copy == NULL) {
        if (out_status != NULL) {
            *out_status = status;
        }
        return NULL;
    }

    memcpy(copy, text, length + 1U);
    return copy;
}

static SneStatus sne_circuit_reserve_nodes(SneCircuit *circuit, size_t needed) {
    size_t new_capacity = 0U;
    SneCircuitNode **new_nodes = NULL;
    SneStatus status = SNE_OK;

    if (needed <= circuit->capacity) {
        return SNE_OK;
    }

    new_capacity = (circuit->capacity == 0U)
                   ? SNE_CIRCUIT_INITIAL_NODE_CAPACITY
                   : circuit->capacity;

    while (new_capacity < needed) {
        if (new_capacity > (SIZE_MAX / 2U)) {
            return SNE_ERR_OVERFLOW;
        }
        new_capacity *= 2U;
    }

    new_nodes = (SneCircuitNode **)sne_calloc(new_capacity, sizeof(*new_nodes), &status);
    if (new_nodes == NULL) {
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    if (circuit->nodes != NULL && circuit->num_slots > 0U) {
        memcpy(new_nodes, circuit->nodes, circuit->num_slots * sizeof(*new_nodes));
    }

    SNE_SAFE_FREE(circuit->nodes);
    circuit->nodes = new_nodes;
    circuit->capacity = new_capacity;

    return SNE_OK;
}

static SneStatus sne_circuit_reserve_edges(
    SneCircuitEdge **edges,
    size_t *capacity,
    size_t used,
    size_t needed
) {
    size_t new_capacity = 0U;
    SneCircuitEdge *new_edges = NULL;
    SneStatus status = SNE_OK;

    if (needed <= *capacity) {
        return SNE_OK;
    }

    new_capacity = (*capacity == 0U)
                   ? SNE_CIRCUIT_INITIAL_EDGE_CAPACITY
                   : *capacity;

    while (new_capacity < needed) {
        if (new_capacity > (SIZE_MAX / 2U)) {
            return SNE_ERR_OVERFLOW;
        }
        new_capacity *= 2U;
    }

    new_edges = (SneCircuitEdge *)sne_calloc(new_capacity, sizeof(*new_edges), &status);
    if (new_edges == NULL) {
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    if (*edges != NULL && used > 0U) {
        memcpy(new_edges, *edges, used * sizeof(*new_edges));
    }

    SNE_SAFE_FREE(*edges);
    *edges = new_edges;
    *capacity = new_capacity;

    return SNE_OK;
}

static int sne_circuit_edge_matches(
    const SneCircuitEdge *edge,
    size_t from_id,
    uint8_t from_port,
    size_t to_id,
    uint8_t to_port
) {
    if (edge->from_node != from_id) {
        return 0;
    }
    if (edge->from_port != from_port) {
        return 0;
    }
    if (edge->to_node != to_id) {
        return 0;
    }
    if (edge->to_port != to_port) {
        return 0;
    }
    return 1;
}

static void sne_circuit_erase_edge(SneCircuitEdge *edges, size_t *count, size_t index) {
    size_t i = 0U;

    if (edges == NULL || count == NULL || index >= *count) {
        return;
    }

    for (i = index; (i + 1U) < *count; ++i) {
        edges[i] = edges[i + 1U];
    }

    --(*count);
    memset(&edges[*count], 0, sizeof(edges[*count]));
}

static void sne_circuit_detach_edge(
    SneCircuitEdge *edges,
    size_t *count,
    size_t from_id,
    uint8_t from_port,
    size_t to_id,
    uint8_t to_port
) {
    size_t i = 0U;

    if (edges == NULL || count == NULL) {
        return;
    }

    for (i = 0U; i < *count; ++i) {
        if (sne_circuit_edge_matches(&edges[i], from_id, from_port, to_id, to_port)) {
            sne_circuit_erase_edge(edges, count, i);
            return;
        }
    }
}

SneCircuit *sne_circuit_create(
    const char *name
) {
    SneCircuit *circuit = NULL;
    SneStatus status = SNE_OK;

    circuit = (SneCircuit *)sne_calloc(1U, sizeof(*circuit), &status);
    if (circuit == NULL) {
        return NULL;
    }

    if (name != NULL) {
        circuit->name = sne_circuit_strdup(name, &status);
        if (circuit->name == NULL) {
            SNE_SAFE_FREE(circuit);
            return NULL;
        }
    }

    return circuit;
}

void sne_circuit_destroy(
    SneCircuit *circuit
) {
    size_t i = 0U;

    if (circuit == NULL) {
        return;
    }

    if (circuit->nodes != NULL) {
        for (i = 0U; i < circuit->num_slots; ++i) {
            SneCircuitNode *node = circuit->nodes[i];

            if (node == NULL) {
                continue;
            }

            SNE_SAFE_FREE(node->name);
            SNE_SAFE_FREE(node->inputs);
            SNE_SAFE_FREE(node->outputs);
            SNE_SAFE_FREE(node);
        }

        SNE_SAFE_FREE(circuit->nodes);
    }

    SNE_SAFE_FREE(circuit->name);
    SNE_SAFE_FREE(circuit);
}

SneStatus sne_circuit_add_node(
    SneCircuit *circuit,
    SneCircuitNodeType type,
    const char *name,
    SneCircuitNode **out_node
) {
    SneCircuitNode *node = NULL;
    SneStatus status = SNE_OK;

    if (out_node != NULL) {
        *out_node = NULL;
    }

    if (circuit == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    status = sne_circuit_validate_type(type);
    if (status != SNE_OK) {
        return status;
    }

    status = sne_circuit_reserve_nodes(circuit, circuit->num_slots + 1U);
    if (status != SNE_OK) {
        return status;
    }

    node = (SneCircuitNode *)sne_calloc(1U, sizeof(*node), &status);
    if (node == NULL) {
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    if (name != NULL) {
        node->name = sne_circuit_strdup(name, &status);
        if (node->name == NULL) {
            SNE_SAFE_FREE(node);
            return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
        }
    }

    node->id = circuit->num_slots;
    node->type = type;
    node->constant_value = 0U;

    circuit->nodes[circuit->num_slots] = node;
    ++circuit->num_slots;
    ++circuit->num_live_nodes;

    if (out_node != NULL) {
        *out_node = node;
    }

    return SNE_OK;
}

SneStatus sne_circuit_remove_node(
    SneCircuit *circuit,
    size_t node_id
) {
    SneCircuitNode *node = NULL;
    size_t i = 0U;

    if (circuit == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (node_id >= circuit->num_slots) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    node = circuit->nodes[node_id];
    if (node == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i < node->num_inputs; ++i) {
        const SneCircuitEdge edge = node->inputs[i];
        SneCircuitNode *source = circuit->nodes[edge.from_node];

        if (source == NULL) {
            continue;
        }

        sne_circuit_detach_edge(
            source->outputs,
            &source->num_outputs,
            edge.from_node,
            edge.from_port,
            node_id,
            edge.to_port
        );
    }

    for (i = 0U; i < node->num_outputs; ++i) {
        const SneCircuitEdge edge = node->outputs[i];
        SneCircuitNode *target = circuit->nodes[edge.to_node];

        if (target == NULL) {
            continue;
        }

        sne_circuit_detach_edge(
            target->inputs,
            &target->num_inputs,
            node_id,
            edge.from_port,
            edge.to_node,
            edge.to_port
        );
    }

    SNE_SAFE_FREE(node->name);
    SNE_SAFE_FREE(node->inputs);
    SNE_SAFE_FREE(node->outputs);
    SNE_SAFE_FREE(node);

    circuit->nodes[node_id] = NULL;
    --circuit->num_live_nodes;

    return SNE_OK;
}

SneStatus sne_circuit_add_edge(
    SneCircuit *circuit,
    size_t from_id,
    uint8_t from_port,
    size_t to_id,
    uint8_t to_port
) {
    SneCircuitNode *from = NULL;
    SneCircuitNode *to = NULL;
    SneStatus status = SNE_OK;
    size_t i = 0U;

    if (circuit == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (from_id >= circuit->num_slots || to_id >= circuit->num_slots) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    if (from_id == to_id) {
        return SNE_ERR_INVALID_ARG;
    }

    from = circuit->nodes[from_id];
    to = circuit->nodes[to_id];

    if (from == NULL || to == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i < to->num_inputs; ++i) {
        if (to->inputs[i].to_port == to_port) {
            return SNE_ERR_INVALID_ARG;
        }
    }

    status = sne_circuit_reserve_edges(
        &from->outputs,
        &from->output_capacity,
        from->num_outputs,
        from->num_outputs + 1U
    );
    if (status != SNE_OK) {
        return status;
    }

    status = sne_circuit_reserve_edges(
        &to->inputs,
        &to->input_capacity,
        to->num_inputs,
        to->num_inputs + 1U
    );
    if (status != SNE_OK) {
        return status;
    }

    from->outputs[from->num_outputs].from_node = from_id;
    from->outputs[from->num_outputs].from_port = from_port;
    from->outputs[from->num_outputs].to_node = to_id;
    from->outputs[from->num_outputs].to_port = to_port;
    ++from->num_outputs;

    to->inputs[to->num_inputs] = from->outputs[from->num_outputs - 1U];
    ++to->num_inputs;

    return SNE_OK;
}

SneStatus sne_circuit_remove_edge(
    SneCircuit *circuit,
    size_t from_id,
    uint8_t from_port,
    size_t to_id,
    uint8_t to_port
) {
    SneCircuitNode *from = NULL;
    SneCircuitNode *to = NULL;
    size_t i = 0U;
    int found = 0;

    if (circuit == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (from_id >= circuit->num_slots || to_id >= circuit->num_slots) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    from = circuit->nodes[from_id];
    to = circuit->nodes[to_id];

    if (from == NULL || to == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    for (i = 0U; i < from->num_outputs; ++i) {
        if (sne_circuit_edge_matches(&from->outputs[i], from_id, from_port, to_id, to_port)) {
            found = 1;
            break;
        }
    }

    if (!found) {
        return SNE_ERR_INVALID_ARG;
    }

    sne_circuit_erase_edge(from->outputs, &from->num_outputs, i);
    sne_circuit_detach_edge(to->inputs, &to->num_inputs, from_id, from_port, to_id, to_port);

    return SNE_OK;
}

SneCircuitNode *sne_circuit_get_node(
    const SneCircuit *circuit,
    size_t node_id
) {
    if (circuit == NULL || circuit->nodes == NULL) {
        return NULL;
    }

    if (node_id >= circuit->num_slots) {
        return NULL;
    }

    return circuit->nodes[node_id];
}

size_t sne_circuit_node_count(
    const SneCircuit *circuit
) {
    if (circuit == NULL) {
        return 0U;
    }

    return circuit->num_live_nodes;
}
