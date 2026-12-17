#ifndef SNE_ENGINEERING_CIRCUIT_VERIFY_H
#define SNE_ENGINEERING_CIRCUIT_VERIFY_H

/**
 * @file circuit_verify.h
 * @brief Circuit verification: structural validation, truth table
 *        extraction and comparison against an expected truth table.
 *
 * Stage 4.3 scope. Built on the Stage 4.2 simulation: cycles of any
 * length are rejected when the simulation is prepared.
 */

#include "core/sne_core.h"
#include "engineering/circuit.h"
#include "engineering/circuit_sim.h"
#include "engineering/truth_table.h"

#include <stddef.h>

/**
 * @brief Check that a circuit can be simulated.
 *
 * Rejects cycles of any length, nodes whose fan-in does not match
 * their kind, and gates with an undriven input port. An empty circuit
 * is valid.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_LOGIC_CYCLE,
 *         SNE_ERR_INVALID_ARG or an allocation error.
 */
SneStatus sne_circuit_verify_structure(
    SneCircuit *circuit
);

/**
 * @brief Extract the truth table of one node of the circuit.
 *
 * input_ids lists every INPUT node of the circuit exactly once; the
 * first id is the most significant column of the table. output_id may
 * be any live node. out_table must be zero-initialised; on failure it
 * is left without an allocation.
 * @return SNE_OK, SNE_ERR_NULL_PTR, SNE_ERR_INVALID_ARG,
 *         SNE_ERR_LOGIC_CYCLE or an allocation error.
 */
SneStatus sne_circuit_to_truth_table(
    SneCircuit *circuit,
    const size_t *input_ids,
    size_t num_inputs,
    size_t output_id,
    SneTruthTable *out_table
);

/**
 * @brief Compare a circuit node against an expected truth table.
 *
 * Arguments follow sne_circuit_to_truth_table. A table whose shape
 * differs from num_inputs is a caller error (SNE_ERR_INVALID_ARG), not
 * a mismatch. *out_match is 1 when every row agrees, otherwise 0.
 */
SneStatus sne_circuit_matches_truth_table(
    SneCircuit *circuit,
    const size_t *input_ids,
    size_t num_inputs,
    size_t output_id,
    const SneTruthTable *expected,
    int *out_match
);

#endif /* SNE_ENGINEERING_CIRCUIT_VERIFY_H */
