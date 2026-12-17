#ifndef SNE_ENGINEERING_CIRCUIT_H
#define SNE_ENGINEERING_CIRCUIT_H

/**
 * @file circuit.h
 * @brief Circuit graph (DAG) data structures: nodes, edges, create/destroy.
 *
 * Stage 4.1 scope: structure only. No simulation and no verification.
 */

#include "core/sne_core.h"
#include <stddef.h>
#include <stdint.h>

/** @brief Kind of a circuit node. */
typedef enum SneCircuitNodeType {
    SNE_CIRCUIT_NODE_INPUT = 0,
    SNE_CIRCUIT_NODE_OUTPUT,
    SNE_CIRCUIT_NODE_AND,
    SNE_CIRCUIT_NODE_OR,
    SNE_CIRCUIT_NODE_NOT,
    SNE_CIRCUIT_NODE_NAND,
    SNE_CIRCUIT_NODE_NOR,
    SNE_CIRCUIT_NODE_XOR,
    SNE_CIRCUIT_NODE_XNOR,
    SNE_CIRCUIT_NODE_BUFFER,
    SNE_CIRCUIT_NODE_CONSTANT
 } SneCircuitNodeType;

/**
 * @brief Directed connection from an output port of one node
 *        to an input port of another node.
 */
typedef struct SneCircuitEdge {
    size_t from_node;   /**< Source node id. */
    size_t to_node;     /**< Destination node id. */
    uint8_t from_port;  /**< Output port index on the source node. */
    uint8_t to_port;    /**< Input port index on the destination node. */
} SneCircuitEdge;

/**
 * @brief One node of the circuit graph.
 *
 * Edge arrays are owned by the node. Each edge is stored in the
 * output list of its source node and the input list of its
 * destination node.
 */
typedef struct SneCircuitNode {
    size_t id;                  /**< Stable id (slot index in the circuit). */
    SneCircuitNodeType type;    /**< Node kind. */
    char *name;                 /**< Owned copy of the name, may be NULL. */
    uint8_t constant_value;     /**<< 0 or 1. Only for SNE_CIRCUIT_NODE_CONSTANT. */

    SneCircuitEdge *inputs;     /**< Incoming edges. */
    size_t num_inputs;          /**< Number of incoming edges. */
    size_t input_capacity;     /**<< Allocated incoming edge slots. */

    SneCircuitEdge *outputs;    /**< Outgoing edges. */
    size_t num_outputs;         /**<< Number of outgoing edges. */
    size_t output_capacity;    /**<< Allocated outgoing edge slots. */

    void *user_data;            /**< Caller data, never freed by SNE. */
} SneCircuitNode;

/**
 * @brief Circuit graph (directed acyclic graph).
 *
 * nodes is an array of node pointers so that node addresses stay
 * valid when the array grows. A removed node leaves a NULL slot;
 * node ids are not reused.
 */
typedef struct SneCircuit {
    char *name;                 /**<< Owned copy of the circuit name, may be NULL. */
    SneCircuitNode **nodes;     /**< Node slots, NULL for removed nodes. */
    size_t num_slots;           /**<< Used slots, also the next node id. */
    size_t num_live_nodes;       /**< Nodes still present in the graph. */
    size_t capacity;            /**< Allocated node slots. */
} SneCircuit;

/**
 * @brief Create an empty circuit.
 * @param name Circuit name (copied), may be NULL.
 * @return New circuit, or NULL on allocation failure.
 */
SneCircuit *sne_circuit_create(
    const char *name
);

/**
 * @brief Free the circuit, all nodes, names and edge arrays.
 *        user_data pointers are not freed. NULL is accepted.
 */
void sne_circuit_destroy(
    SneCircuit *circuit
);

/**
 * @brief Add a node to the circuit.
 * @param circuit  Target circuit.
 * @param type     Node kind.
 * @param name     Node name (copied), may be NULL.
 * @param out_node Optional; receives the new node.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_INVALID_ARG,
 *         SNE_ERR_OVERFLOW or SNE_ERR_ALLOC_FAILED.
 */
SneStatus sne_circuit_add_node(
    SneCircuit *circuit,
    SneCircuitNodeType type,
    const char *name,
    SneCircuitNode **out_node
);

/**
 * @brief Remove a node and every edge connected to it.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_OUT_OF_RANGE
 *         or SNE_ERR_INVALID_ARG if the node was already removed.
 */
SneStatus sne_circuit_remove_node(
    SneCircuit *circuit,
    size_t node_id
);

/**
 * @brief Connect from_id:from_port to to_id:to_port.
 *
 * Rejects a self-loop (from_id == to_id) and a second edge
 * driving a to_port that is already driven. Longer cycles are
 * not detected here; that is Stage 4.3 verification work.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_OUT_OF_RANGE,
 *         SNE_ERR_INVALID_ARG, SNE_ERR_OVERFLOW or SNE_ERR_ALLOC_FAILED.
 */
SneStatus sne_circuit_add_edge(
    SneCircuit *circuit,
    size_t from_id,
    uint8_t from_port,
    size_t to_id,
    uint8_t to_port
);

/**
 * @brief Remove the edge from_id:from_port -> to_id:to_port.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_OUT_OF_RANGE
 *         or SNE_ERR_INVALID_ARG if the edge does not exist.
 */
SneStatus sne_circuit_remove_edge(
    SneCircuit *circuit,
    size_t from_id,
    uint8_t from_port,
    size_t to_id,
    uint8_t to_port
);

/**
 * @brief Look up a node by id.
 * @return The node, or NULL if circuit is NULL, id is out of range
 *         or the node was removed.
 */
SneCircuitNode *sne_circuit_get_node(
    const SneCircuit *circuit,
    size_t node_id
);

/**
 * @brief Number of nodes still present in the circuit.
 * @return Live node count, or 0 when circuit is NULL.
 */
size_t sne_circuit_node_count(
    const SneCircuit *circuit
);

#endif /* SNE_ENGINEERING_CIRCUIT_H */
