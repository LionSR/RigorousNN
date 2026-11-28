#!/usr/bin/env python3
"""Run the Lean milestone axiom audit and reject nonstandard transitive axioms."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}

DECLARATIONS = [
    # Chapter 1: FNN UAT
    "RigorousNN.FNN.trigRidge_dense",
    "RigorousNN.FNN.uat_of_oneDim",
    "RigorousNN.FNN.sigmoidal_oneDim_uat",
    "RigorousNN.FNN.cybenko_uat",
    "RigorousNN.FNN.relu_uat",
    "RigorousNN.FNN.not_universal_of_polynomial",
    "RigorousNN.FNN.llps_oneDim_uat",
    "RigorousNN.FNN.llps_uat",
    "RigorousNN.FNN.quantum_state_uat_of_universal",
    "RigorousNN.FNN.sigmoidal_quantum_state_uat",
    "RigorousNN.FNN.relu_quantum_state_uat",
    "RigorousNN.FNN.llps_quantum_state_uat",
    # Chapter 2: RBM UAT
    "RigorousNN.RBM.BinaryRBM.eval_eq_prod",
    "RigorousNN.RBM.BinaryRBM.eval_mul",
    "RigorousNN.RBM.SpinRBM.eval_eq_prod",
    "RigorousNN.RBM.binaryToSpin_eval",
    "RigorousNN.RBM.spinToBinary_eval",
    "RigorousNN.RBM.classical_rbm_uat_l1",
    "RigorousNN.RBM.classical_rbm_uat_kl",
    "RigorousNN.RBM.complex_rbm_quantum_uat",
    # Chapter 3: Stabilizer, Hypergraph, and Topological RBM States
    "RigorousNN.Stabilizer.parityConstraintRBM_eval",
    "RigorousNN.Stabilizer.hadamardWeight_sum",
    "RigorousNN.Stabilizer.czGadgetRBM_eval",
    "RigorousNN.Stabilizer.graphState_rbm",
    "RigorousNN.Stabilizer.cczGadgetRBM_eval",
    "RigorousNN.Stabilizer.hypergraph3State_rbm",
    "RigorousNN.Stabilizer.QuadraticNormalForm.toRBM_eval",
    "RigorousNN.Stabilizer.compressParityConstraints",
    "RigorousNN.Stabilizer.QuadraticNormalForm.exists_efficient_rbm",
    "RigorousNN.Stabilizer.BinaryGaussSum.elim_one",
    "RigorousNN.Stabilizer.BinaryGaussSum.elim_all",
    "RigorousNN.Stabilizer.cliffordCircuit_has_exact_rbm",
    "RigorousNN.Stabilizer.toricCodeVertex_rbm",
    "RigorousNN.Stabilizer.wStateUnary_rbm",
    "RigorousNN.Stabilizer.cosineLinearFactor_rbm",
    "RigorousNN.Stabilizer.cosinePoly_rbm",
    "RigorousNN.Stabilizer.symmetricFunction_rbm_of_ne_zero",
    "RigorousNN.Stabilizer.symmetricFunction_rbm",
    "RigorousNN.Stabilizer.hyperedgeK_rbm",
    "RigorousNN.Stabilizer.hypergraphState_rbm",
    "RigorousNN.Stabilizer.fixedHammingWeight_rbm",
    "RigorousNN.Stabilizer.czxPlaquette_rbm",
    "RigorousNN.Stabilizer.akltMPTensor_mpv_formula",
    "RigorousNN.Stabilizer.akltUnary_rbm",
    # Chapter 4: RBMs, EPS, String-Bond States, Jastrow, and Majumdar-Ghosh
    "RigorousNN.SBS.shortRangeRBM_is_eps",
    "RigorousNN.SBS.shortRangeRBM_withBias_is_eps",
    "RigorousNN.SBS.StringBondState.ofMPSTensor_eval",
    "RigorousNN.SBS.rbm_is_sbs_bondDim_two",
    "RigorousNN.SBS.rbm_is_sbs_bondDim_le_two",
    "RigorousNN.SBS.twoSpin_nonvanishing_rbm",
    "RigorousNN.SBS.jastrow_nonvanishing_rbm",
    "RigorousNN.SBS.singletSpinRBM_eval",
    "RigorousNN.SBS.majumdarGhosh_rbm",
    "RigorousNN.SBS.laughlin_rbm",
    # Chapter 5: Deep Boltzmann Machines for Quantum Circuits and Tensor Networks
    "RigorousNN.DBM.DeepBM.eval_mul",
    "RigorousNN.DBM.edgeSplit_gadget",
    "RigorousNN.DBM.fbm_to_dbm",
    "RigorousNN.DBM.phaseGadget_eval",
    "RigorousNN.DBM.fusionRuleI_eval",
    "RigorousNN.DBM.fusionRuleII_eval",
    "RigorousNN.DBM.nBodySpinRBM",
    "RigorousNN.DBM.walsh_inversion",
    "RigorousNN.DBM.exactNonvanishing_rbm",
    "RigorousNN.DBM.exactFunction_to_dbm",
    "RigorousNN.DBM.UniversalGate.Z_eq_phaseShift",
    "RigorousNN.DBM.quantumCircuit_to_dbm",
    "RigorousNN.DBM.factorGraph_to_dbm",
    "RigorousNN.DBM.mps_to_dbm",
    "RigorousNN.DBM.peps_to_dbm",
    # Chapter 6: Constructive Exact DBM Imaginary-Time Evolution
    "RigorousNN.ConstructiveDBM.twoBodyDecoupling",
    "RigorousNN.ConstructiveDBM.fourBodyDecoupling",
    "RigorousNN.ConstructiveDBM.iPiOverSixConstraint",
    "RigorousNN.ConstructiveDBM.nBodyIsingSpinRBM_eval",
    "RigorousNN.ConstructiveDBM.nBodyIsingRBM",
    "RigorousNN.ConstructiveDBM.plusStateSpinDBM_eval",
    "RigorousNN.ConstructiveDBM.mulSpinRBM_eval",
    "RigorousNN.ConstructiveDBM.nBodyDiagPropagator_dbm",
    "RigorousNN.ConstructiveDBM.tfiFieldMatrix_eq",
    "RigorousNN.ConstructiveDBM.tfiDiagPropagator_dbm",
    "RigorousNN.ConstructiveDBM.tfiFieldPropagator_dbm",
    "RigorousNN.ConstructiveDBM.tfiTrotterKSteps_dbm",
    "RigorousNN.ConstructiveDBM.bipartiteGauge_conjugation",
    "RigorousNN.ConstructiveDBM.heisenbergBondMatrix_apply",
    "RigorousNN.ConstructiveDBM.heisenbergBond1d3h_dbm",
    "RigorousNN.ConstructiveDBM.heisenbergTrotterKSteps_dbm",
]


def check_output(output: str) -> None:
    entries = re.findall(r"depends on axioms:\s*\[([^]]*)\]", output)
    if not entries:
        raise ValueError("No axiom audit entries found; refusing an empty audit")
    for entry in entries:
        names = {name.strip() for name in entry.split(",") if name.strip()}
        unexpected = names - ALLOWED
        if unexpected:
            raise ValueError(f"Nonstandard axiom dependencies: {sorted(unexpected)}")


def main() -> int:
    source = "import RigorousNN\n" + "\n".join(
        f"#print axioms {name}" for name in DECLARATIONS
    ) + "\n"
    run = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=source,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(run.stdout, end="")
    if run.returncode:
        return run.returncode
    try:
        check_output(run.stdout)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Axiom audit passed ({len(DECLARATIONS)} declarations): only standard foundational axioms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
