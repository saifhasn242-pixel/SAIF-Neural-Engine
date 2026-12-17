#ifndef SNE_ENGINEERING_CIRCUIT_SIM_H
#define SNE_ENGINEERING_CIRCUIT_SIM_H

/**
 * @file circuit_sim.h
 * @brief Combinational signal-flow simulation over a circuit DAG.
 *
 * Stage 4.2 scope: evaluate every node once, in a topological order
 * computed when the simulation is prepared. Cycle detection is part of
 * that preparation, so a circuit that cannot be ordered is rejected
 * before any value is produced.
 */

#include "core/sne_core.h"
#include "engineering/circuit.h"

#include <stddef.h>
#include <stdint.h>

/**
 * @brief Simulation state bound to one circuit.
 *
 * The circuit is borrowed, never owned: sne_circuit_sim_destroy frees
 * only the simulation buffers. The circuit must outlive the simulation
 * and must not be modified while a simulation is prepared.
 */
typedef struct SneCircuitSim {
    SneCircuit *circuit;   /**< Borrowed circuit. */
    size_t *order;         /**< Node ids in topological order. */
    size_t num_order;      /**< Length of order. */
    uint8_t *values;       /**< Output value per node slot. */
    size_t num_slots;      /**< Length of values. */
} SneCircuitSim;

/**
 * @brief Prepare a simulation: allocate buffers and compute the order.
 *
 * sim must be zero-initialised or previously destroyed. On failure sim
 * is left zeroed and holds no allocation.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_ALLOC_FAILED,
 *         SNE_ERR_OVERFLOW or SNE_ERR_LOGIC_CYCLE.
 */
SneStatus sne_circuit_sim_init(
    SneCircuitSim *sim,
    SneCircuit *circuit
);

/**
 * @brief Free the simulation buffers. The circuit is not touched.
 *        NULL is accepted and a zeroed sim is safe to destroy twice.
 */
void sne_circuit_sim_destroy(
    SneCircuitSim *sim
);

/**
 * @brief Drive an INPUT or CONSTANT node.
 * @param value 0 or 1.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_OUT_OF_RANGE,
 *         SNE_ERR_INVALID_ARG or SNE_ERR_INVALID_FORMAT when the
 *         simulation is not prepared.
 */
SneStatus sne_circuit_sim_set_input(
    SneCircuitSim *sim,
    size_t node_id,
    uint8_t value
);

/**
 * @brief Evaluate every node once, in topological order.
 *
 * INPUT values are kept as driven, CONSTANT nodes take their value from
 * the simulation state (set with sne_circuit_sim_set_input), and every
 * other node is recomputed from its input ports. A node whose input ports
 * are not fully driven, or whose fan-in does not match its kind, is
 * rejected with SNE_ERR_INVALID_ARG.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_INVALID_FORMAT,
 *         SNE_ERR_OUT_OF_RANGE or SNE_ERR_INVALID_ARG.
 */
SneStatus sne_circuit_sim_evaluate(
    SneCircuitSim *sim
);

/**
 * @brief Read the value produced by a node.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_OUT_OF_RANGE or
 *         SNE_ERR_INVALID_FORMAT when the simulation is not prepared.
 */
SneStatus sne_circuit_sim_get_value(
    const SneCircuitSim *sim,
    size_t node_id,
    uint8_t *out_value
);

/**
 * @brief Number of nodes in the topological order.
 * @return Order length, or 0 when sim is NULL or not prepared.
 */
size_t sne_circuit_sim_node_count(
    const SneCircuitSim *sim
);

#endif /* SNE_ENGINEERING_CIRCUIT_SIM_H */