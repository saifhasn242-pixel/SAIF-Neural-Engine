#include "engineering/circuit_sim.h"
#include "core/sne_memory.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define SNE_CIRCUIT_SIM_MAX_PORTS ((size_t)256U)

static SneStatus sne_circuit_sim_collect_inputs(
    const SneCircuitSim *sim,
    const SneCircuitNode *node,
    uint8_t *out_values
) {
    uint8_t seen[SNE_CIRCUIT_SIM_MAX_PORTS];
    size_t i = 0U;
    size_t port = 0U;

    if (node->num_inputs > SNE_CIRCUIT_SIM_MAX_PORTS) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    memset(seen, 0, sizeof(seen));

    for (i = 0U; i < node->num_inputs; ++i) {
        const SneCircuitEdge edge = node->inputs[i];

        if (edge.from_node >= sim->num_slots) {
            return SNE_ERR_OUT_OF_RANGE;
        }

        if ((size_t)edge.to_port >= node->num_inputs) {
            return SNE_ERR_INVALID_ARG;
        }

        if (seen[edge.to_port] != 0U) {
            return SNE_ERR_INVALID_ARG;
        }

        seen[edge.to_port] = 1U;
        out_values[edge.to_port] = sim->values[edge.from_node];
    }

    for (port = 0U; port < node->num_inputs; ++port) {
        if (seen[port] == 0U) {
            return SNE_ERR_INVALID_ARG;
        }
    }

    return SNE_OK;
}

static SneStatus sne_circuit_sim_fold_gate(
    SneCircuitNodeType type,
    const uint8_t *inputs,
    size_t num_inputs,
    uint8_t *out_value
) {
    size_t i = 0U;
    uint8_t acc = 0U;

    if (num_inputs < 2U) {
        return SNE_ERR_INVALID_ARG;
    }

    switch (type) {
    case SNE_CIRCUIT_NODE_AND:
    case SNE_CIRCUIT_NODE_NAND:
        acc = 1U;
        for (i = 0U; i < num_inputs; ++i) {
            acc = (uint8_t)(acc & (inputs[i] != 0U ? 1U : 0U));
        }
        if (type == SNE_CIRCUIT_NODE_NAND) {
            acc = (uint8_t)(acc == 0U ? 1U : 0U);
        }
        break;

    case SNE_CIRCUIT_NODE_OR:
    case SNE_CIRCUIT_NODE_NOR:
        acc = 0U;
        for (i = 0U; i < num_inputs; ++i) {
            acc = (uint8_t)(acc | (inputs[i] != 0U ? 1U : 0U));
        }
        if (type == SNE_CIRCUIT_NODE_NOR) {
            acc = (uint8_t)(acc == 0U ? 1U : 0U);
        }
        break;

    case SNE_CIRCUIT_NODE_XOR:
    case SNE_CIRCUIT_NODE_XNOR:
        acc = 0U;
        for (i = 0U; i < num_inputs; ++i) {
            acc = (uint8_t)(acc ^ (inputs[i] != 0U ? 1U : 0U));
        }
        if (type == SNE_CIRCUIT_NODE_XNOR) {
            acc = (uint8_t)(acc == 0U ? 1U : 0U);
        }
        break;

    default:
        return SNE_ERR_INVALID_ARG;
    }

    *out_value = acc;
    return SNE_OK;
}

static SneStatus sne_circuit_sim_eval_node(
    const SneCircuitSim *sim,
    const SneCircuitNode *node,
    uint8_t *out_value
) {
    uint8_t inputs[SNE_CIRCUIT_SIM_MAX_PORTS];
    SneStatus status = SNE_OK;

    switch (node->type) {
    case SNE_CIRCUIT_NODE_INPUT:
        if (node->num_inputs != 0U) {
            return SNE_ERR_INVALID_ARG;
        }
        *out_value = (uint8_t)(sim->values[node->id] != 0U ? 1U : 0U);
        return SNE_OK;

    case SNE_CIRCUIT_NODE_CONSTANT:
        if (node->num_inputs != 0U) {
            return SNE_ERR_INVALID_ARG;
        }
        *out_value = (uint8_t)(sim->values[node->id] != 0U ? 1U : 0U);
        return SNE_OK;

    case SNE_CIRCUIT_NODE_NOT:
    case SNE_CIRCUIT_NODE_BUFFER:
    case SNE_CIRCUIT_NODE_OUTPUT:
        if (node->num_inputs != 1U) {
            return SNE_ERR_INVALID_ARG;
        }
        status = sne_circuit_sim_collect_inputs(sim, node, inputs);
        if (status != SNE_OK) {
            return status;
        }
        if (node->type == SNE_CIRCUIT_NODE_NOT) {
            *out_value = (uint8_t)(inputs[0] != 0U ? 0U : 1U);
        } else {
            *out_value = (uint8_t)(inputs[0] != 0U ? 1U : 0U);
        }
        return SNE_OK;

    case SNE_CIRCUIT_NODE_AND:
    case SNE_CIRCUIT_NODE_OR:
    case SNE_CIRCUIT_NODE_NAND:
    case SNE_CIRCUIT_NODE_NOR:
    case SNE_CIRCUIT_NODE_XOR:
    case SNE_CIRCUIT_NODE_XNOR:
        status = sne_circuit_sim_collect_inputs(sim, node, inputs);
        if (status != SNE_OK) {
            return status;
        }
        return sne_circuit_sim_fold_gate(node->type, inputs, node->num_inputs, out_value);

    default:
        return SNE_ERR_INVALID_ARG;
    }
}

SneStatus sne_circuit_sim_init(
    SneCircuitSim *sim,
    SneCircuit *circuit
) {
    size_t *order = NULL;
    uint8_t *values = NULL;
    size_t *indegree = NULL;
    size_t *queue = NULL;
    size_t head = 0U;
    size_t tail = 0U;
    size_t processed = 0U;
    size_t i = 0U;
    SneStatus status = SNE_OK;

    if (sim == NULL || circuit == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    sim->circuit = NULL;
    sim->order = NULL;
    sim->num_order = 0U;
    sim->values = NULL;
    sim->num_slots = 0U;

    if (circuit->num_slots == 0U) {
        sim->circuit = circuit;
        return SNE_OK;
    }

    order = (size_t *)sne_calloc(circuit->num_slots, sizeof(*order), &status);
    if (order == NULL) {
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    values = (uint8_t *)sne_calloc(circuit->num_slots, sizeof(*values), &status);
    if (values == NULL) {
        SNE_SAFE_FREE(order);
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    indegree = (size_t *)sne_calloc(circuit->num_slots, sizeof(*indegree), &status);
    if (indegree == NULL) {
        SNE_SAFE_FREE(order);
        SNE_SAFE_FREE(values);
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    queue = (size_t *)sne_calloc(circuit->num_slots, sizeof(*queue), &status);
    if (queue == NULL) {
        SNE_SAFE_FREE(order);
        SNE_SAFE_FREE(values);
        SNE_SAFE_FREE(indegree);
        return (status != SNE_OK) ? status : SNE_ERR_ALLOC_FAILED;
    }

    for (i = 0U; i < circuit->num_slots; ++i) {
        const SneCircuitNode *node = circuit->nodes[i];

        if (node == NULL) {
            continue;
        }

        indegree[i] = node->num_inputs;
        if (indegree[i] == 0U) {
            queue[tail] = i;
            ++tail;
        }
    }

    while (head < tail) {
        const size_t id = queue[head];
        const SneCircuitNode *node = circuit->nodes[id];
        size_t e = 0U;

        ++head;
        order[processed] = id;
        ++processed;

        if (node == NULL) {
            continue;
        }

        for (e = 0U; e < node->num_outputs; ++e) {
            const size_t target = node->outputs[e].to_node;

            if (target >= circuit->num_slots) {
                continue;
            }

            if (circuit->nodes[target] == NULL) {
                continue;
            }

            if (indegree[target] == 0U) {
                continue;
            }

            --indegree[target];
            if (indegree[target] == 0U) {
                queue[tail] = target;
                ++tail;
            }
        }
    }

    if (processed != circuit->num_live_nodes) {
        SNE_SAFE_FREE(order);
        SNE_SAFE_FREE(values);
        SNE_SAFE_FREE(indegree);
        SNE_SAFE_FREE(queue);
        return SNE_ERR_LOGIC_CYCLE;
    }

    SNE_SAFE_FREE(indegree);
    SNE_SAFE_FREE(queue);

    sim->circuit = circuit;
    sim->order = order;
    sim->num_order = processed;
    sim->values = values;
    sim->num_slots = circuit->num_slots;

    return SNE_OK;
}

void sne_circuit_sim_destroy(
    SneCircuitSim *sim
) {
    if (sim == NULL) {
        return;
    }

    SNE_SAFE_FREE(sim->order);
    SNE_SAFE_FREE(sim->values);
    sim->circuit = NULL;
    sim->num_order = 0U;
    sim->num_slots = 0U;
}

SneStatus sne_circuit_sim_set_input(
    SneCircuitSim *sim,
    size_t node_id,
    uint8_t value
) {
    SneCircuitNode *node = NULL;

    if (sim == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sim->circuit == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    if (node_id >= sim->num_slots) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    if (value > 1U) {
        return SNE_ERR_INVALID_ARG;
    }

    node = sim->circuit->nodes[node_id];
    if (node == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    if (node->type != SNE_CIRCUIT_NODE_INPUT && node->type != SNE_CIRCUIT_NODE_CONSTANT) {
        return SNE_ERR_INVALID_ARG;
    }

    sim->values[node_id] = value;
    return SNE_OK;
}

SneStatus sne_circuit_sim_evaluate(
    SneCircuitSim *sim
) {
    size_t i = 0U;

    if (sim == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sim->circuit == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    for (i = 0U; i < sim->num_order; ++i) {
        const size_t id = sim->order[i];
        const SneCircuitNode *node = sim->circuit->nodes[id];
        uint8_t value = 0U;
        SneStatus status = SNE_OK;

        if (node == NULL) {
            return SNE_ERR_INVALID_ARG;
        }

        status = sne_circuit_sim_eval_node(sim, node, &value);
        if (status != SNE_OK) {
            return status;
        }

        sim->values[id] = value;
    }

    return SNE_OK;
}

SneStatus sne_circuit_sim_get_value(
    const SneCircuitSim *sim,
    size_t node_id,
    uint8_t *out_value
) {
    if (sim == NULL || out_value == NULL) {
        return SNE_ERR_NULL_PTR;
    }

    if (sim->circuit == NULL) {
        return SNE_ERR_INVALID_FORMAT;
    }

    if (node_id >= sim->num_slots) {
        return SNE_ERR_OUT_OF_RANGE;
    }

    if (sim->circuit->nodes[node_id] == NULL) {
        return SNE_ERR_INVALID_ARG;
    }

    *out_value = sim->values[node_id];
    return SNE_OK;
}

size_t sne_circuit_sim_node_count(
    const SneCircuitSim *sim
) {
    if (sim == NULL || sim->circuit == NULL) {
        return 0U;
    }

    return sim->num_order;
}
