#!/usr/bin/env python3
"""Audit milestone and blueprint declarations and every public project theorem."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}

DECLARATIONS = [
    # Chapter 1: FNN UAT & Variants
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
    "RigorousNN.FNN.relu_quantum_state_exact",
    "RigorousNN.FNN.llps_quantum_state_exact",
    "RigorousNN.FNN.llps_quantum_state_exact_iff",
    "RigorousNN.FNN.vector_llps_uat",
    "RigorousNN.FNN.complex_llps_uat",
    "RigorousNN.FNN.hornik_lp_uat_continuous",
    "RigorousNN.FNN.hornik_lp_uat",
    "RigorousNN.FNN.deriv_not_polynomial_of_not_polynomial",
    "RigorousNN.FNN.hsw_c1_oneDim_uat",
    "RigorousNN.FNN.hsw_c1_ridge_sum_uat",
    "RigorousNN.FNN.hsw_c1_ridge_uat",
    "RigorousNN.FNN.maurey_empirical_bound",
    "RigorousNN.FNN.barron_l2_rate",
    "RigorousNN.FNN.relu_oneDim_quantitative_rate",
    "RigorousNN.FNN.relu_depth_uat",
    "RigorousNN.FNN.IsCPWA.relu_comp",
    "RigorousNN.NN.Layer.regionFactor_le_pow",
    "RigorousNN.NN.Layer.isCPWA_scalar_regionFactor",
    "RigorousNN.FNN.IsCPWA.card_ge_of_alternating",
    "RigorousNN.FNN.tent_iterate_dyadic",
    "RigorousNN.FNN.sawtoothNet_eval",
    "RigorousNN.FNN.IsCPWA.sawtooth_error",
    "RigorousNN.FNN.relu_depth_separation",
    "RigorousNN.FNN.relu_depth_separation_shallow",
    "RigorousNN.NN.Layer.monotone_or_antitone_of_dimLE_one",
    "RigorousNN.FNN.relu_width_one_not_universal",
    "RigorousNN.FNN.yarotskySum_sub_sq",
    "RigorousNN.FNN.yarotskySum_error",
    "RigorousNN.FNN.squareNet_eval",
    "RigorousNN.FNN.relu_square_approx",
    "RigorousNN.FNN.IsCPWA.square_error",
    "RigorousNN.NN.Layer.square_error_lower_bound",
    "RigorousNN.FNN.relu_square_shallow_lower_bound",
    "RigorousNN.NN.Layer.square_error_lower_bound_neurons",
    "RigorousNN.FNN.squareNet_numNeurons",
    "RigorousNN.FNN.relu_never_exact_square",
    "RigorousNN.FNN.relu_pow_two_pow_approx",
    "RigorousNN.FNN.relu_square_depth_separation",
    "RigorousNN.FNN.exists_separating_direction",
    "RigorousNN.FNN.exists_relu_interpolant_along",
    "RigorousNN.FNN.relu_memorization",
    "RigorousNN.FNN.symmetric_function_exact_relu",
    "RigorousNN.FNN.exists_injective_projection",
    "RigorousNN.FNN.relu_memorization_narrow",
    "RigorousNN.NN.Layer.alternating_labels_bound",
    "RigorousNN.FNN.IsCPWA.sawtooth_card_ge",
    "RigorousNN.FNN.sawtoothNet_linear_regions",
    "RigorousNN.FNN.sawtoothNet_numNeurons",
    "RigorousNN.FNN.relu_depth_separation_neurons",
    "RigorousNN.FNN.IsCPWA.alternating_sum_ge",
    "RigorousNN.FNN.relu_depth_separation_average",
    "RigorousNN.FNN.relu_depth_separation_mean",
    "RigorousNN.FNN.narrowNet_eval",
    "RigorousNN.FNN.relu_deep_narrow_of_shallow",
    "RigorousNN.FNN.relu_deep_narrow_uat",
    "RigorousNN.FNN.IsCPWA.exists_shallow_relu",
    "RigorousNN.FNN.isCPWA_affine_add_shallow",
    "RigorousNN.FNN.isCPWA_iff_shallow_relu",
    "RigorousNN.FNN.productNet_eval",
    "RigorousNN.FNN.relu_product_approx",
    "RigorousNN.FNN.relu_depth_separation_multiDim",
    "RigorousNN.FNN.relu_parity_log_depth",
    "RigorousNN.FNN.decode_of_relu",
    "RigorousNN.FNN.ctrlNet_eval",
    "RigorousNN.FNN.bit_recurrence_exact_relu",
    # Chapter 2: RBM Universality & Entanglement Capacity
    "RigorousNN.RBM.BinaryRBM.eval_eq_prod",
    "RigorousNN.RBM.BinaryRBM.eval_mul",
    "RigorousNN.RBM.SpinRBM.eval_eq_prod",
    "RigorousNN.RBM.binaryToSpin_eval",
    "RigorousNN.RBM.spinToBinary_eval",
    "RigorousNN.RBM.classical_rbm_uat_l1",
    "RigorousNN.RBM.classical_rbm_uat_kl",
    "RigorousNN.RBM.complex_rbm_quantum_uat",
    "RigorousNN.RBM.spinWalsh_inversion",
    "RigorousNN.RBM.exactNonvanishing_rbm_tight",
    "RigorousNN.RBM.singlePointZeroRBM_eval_eq_zero_iff",
    "RigorousNN.RBM.complex_rbm_quantum_exact",
    "RigorousNN.RBM.complex_rbm_quantum_exact_le",
    "RigorousNN.RBM.rbm_schmidtRank_le",
    "RigorousNN.RBM.volumeLawRBM_eval",
    "RigorousNN.RBM.rbm_volumeLaw_schmidtRank",
    "RigorousNN.RBM.mps_schmidtRank_le",
    "RigorousNN.RBM.volumeLawRBM_not_mps",
    "RigorousNN.RBM.rbm_volumeLaw_exceeds_mps",
    # Chapter 3: Stabilizer, XS-Stabilizer, Hypergraph, and Topological RBM States
    "RigorousNN.Stabilizer.parityConstraintRBM_eval",
    "RigorousNN.Stabilizer.hadamardWeight_sum",
    "RigorousNN.Stabilizer.czGadgetRBM_eval",
    "RigorousNN.Stabilizer.quadPhaseGadgetRBM_eval",
    "RigorousNN.Stabilizer.csGadgetRBM_eval",
    "RigorousNN.Stabilizer.graphState_rbm",
    "RigorousNN.Stabilizer.cczGadgetRBM_eval",
    "RigorousNN.Stabilizer.hypergraph3State_rbm",
    "RigorousNN.Stabilizer.QuadraticNormalForm.toRBM_eval",
    "RigorousNN.Stabilizer.compressParityConstraints",
    "RigorousNN.Stabilizer.QuadraticNormalForm.exists_efficient_rbm",
    "RigorousNN.Stabilizer.BinaryGaussSum.elim_one",
    "RigorousNN.Stabilizer.BinaryGaussSum.elim_all",
    "RigorousNN.Stabilizer.cliffordCircuit_has_exact_rbm",
    "RigorousNN.Stabilizer.cliffordCircuit_stabilized",
    "RigorousNN.Stabilizer.cliffordCircuit_generators_involution",
    "RigorousNN.Stabilizer.cliffordCircuit_generators_commute",
    "RigorousNN.Stabilizer.cliffordCircuit_unique_stabilizer_state",
    "RigorousNN.Stabilizer.XSNormalForm.exists_efficient_rbm",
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
    # Chapter 4: RBMs, EPS, String-Bond States, Jastrow, Laughlin, and Hierarchy
    "RigorousNN.SBS.shortRangeRBM_is_eps",
    "RigorousNN.SBS.shortRangeRBM_withBias_is_eps",
    "RigorousNN.SBS.StringBondState.ofMPSTensor_eval",
    "RigorousNN.SBS.rbm_is_sbs_bondDim_two",
    "RigorousNN.SBS.rbm_is_sbs_bondDim_le_two",
    "RigorousNN.SBS.twoSpin_nonvanishing_rbm",
    "RigorousNN.SBS.jastrow_nonvanishing_rbm",
    "RigorousNN.SBS.twoSpin_exact_rbm",
    "RigorousNN.SBS.jastrow_exact_rbm",
    "RigorousNN.SBS.jastrow_approx_rbm",
    "RigorousNN.SBS.singletSpinRBM_eval",
    "RigorousNN.SBS.majumdarGhosh_rbm",
    "RigorousNN.SBS.laughlin_rbm",
    "RigorousNN.SBS.eps_to_dbm",
    "RigorousNN.SBS.bondString_to_dbm",
    "RigorousNN.SBS.sbs_to_dbm",
    # Chapter 5: Deep Boltzmann Machines for Circuits, TNS, and Ground States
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
    "RigorousNN.DBM.spectral_filter_groundState_bound",
    "RigorousNN.DBM.imaginaryTime_groundState_approx",
    "RigorousNN.DBM.powerMethod_groundState_approx",
    "RigorousNN.DBM.exists_basis_overlap_ge",
    "RigorousNN.DBM.FactorGraph.applyLocalSum",
    "RigorousNN.DBM.localOpSumPower_to_dbm",
    "RigorousNN.DBM.gapped_localHamiltonian_groundState_dbm",
    # Chapter 6: Constructive Exact DBM Imaginary-Time Evolution & Strang Convergence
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
    "RigorousNN.ConstructiveDBM.tfiStrangStep_iterate_merged",
    "RigorousNN.ConstructiveDBM.tfiStrangKSteps_dbm",
    "RigorousNN.ConstructiveDBM.tfi_strang_error_le",
    "RigorousNN.ConstructiveDBM.tfi_groundState_constructive_dbm",
    "RigorousNN.ConstructiveDBM.bipartiteGauge_conjugation",
    "RigorousNN.ConstructiveDBM.heisenbergBondMatrix_apply",
    "RigorousNN.ConstructiveDBM.heisenbergBond1d3h_dbm",
    "RigorousNN.ConstructiveDBM.heisenbergTrotterKSteps_dbm",
    # Chapter 7: Autoregressive, Tensorial RNN, and Causal Transformer Quantum States
    "RigorousNN.Autoregressive.ARState.norm_sq_eq_one",
    "RigorousNN.Autoregressive.exists_exact_ar_representation",
    "RigorousNN.Autoregressive.exists_exact_ar_representation_up_to_phase",
    "RigorousNN.Autoregressive.openMPS_iff_linearTensorialRNN",
    "RigorousNN.Autoregressive.periodicMPS_to_linearTensorialRNN",
    "RigorousNN.Autoregressive.canonicalMPS_to_arTensorialRNN",
    "RigorousNN.Autoregressive.linearTensorialRNN_schmidtRank_le",
    "RigorousNN.Autoregressive.openMPS_schmidtRank_le",
    "RigorousNN.Autoregressive.linearTensorialRNN_hiddenDim_ge_schmidtRank",
    "RigorousNN.Autoregressive.rbm_volumeLaw_exceeds_linearRNN",
    "RigorousNN.Autoregressive.tensorialRNN2D_areaLaw_schmidtRank_le",
    "RigorousNN.Autoregressive.tensorialRNN2D_achieves_areaLaw",
    "RigorousNN.Autoregressive.CausalTransformerQS.norm_sq_eq_one",
    "RigorousNN.Autoregressive.CausalLinearTransformerQS.norm_sq_eq_one",
    "RigorousNN.Autoregressive.softmax_twoHead_exact_causal_linear",
    "RigorousNN.Autoregressive.softmax_twoHead_exact_causal_linear_nonneg",
    "RigorousNN.Autoregressive.quadraticPhase_exact_twoHead_transformer",
    "RigorousNN.Autoregressive.graphState_exact_twoHead_transformer",
    "RigorousNN.Autoregressive.graphState_exact_oneHead_linear_transformer",
    "RigorousNN.Autoregressive.causal_rref_zmod2",
    "RigorousNN.Autoregressive.stabilizer_exact_threeHead_transformer",
    "RigorousNN.Autoregressive.transformer_volumeLaw_schmidtRank",
    "RigorousNN.Autoregressive.transformer_volumeLaw_exceeds_mps",
    "RigorousNN.Autoregressive.transformer_volumeLaw_exceeds_linearRNN",
    "RigorousNN.Autoregressive.parityPhaseReadout_norm_sq",
    "RigorousNN.Autoregressive.parityPhaseReadout_congr",
    "RigorousNN.Autoregressive.stabilizer_parity_phase_readout",
    "RigorousNN.Autoregressive.prefixCode_injective",
    "RigorousNN.Autoregressive.codeHead_eval",
    "RigorousNN.Autoregressive.arState_exact_oneHead_transformer",
    "RigorousNN.Autoregressive.normalized_state_exact_oneHead_transformer",
    "RigorousNN.Autoregressive.zeroHead_eval_mul",
    "RigorousNN.Autoregressive.oneHeadQuadraticPhaseTransformer_eval_eq",
    "RigorousNN.Autoregressive.quadraticPhase_exact_oneHead_transformer",
    "RigorousNN.Autoregressive.graphState_exact_oneHead_transformer",
    "RigorousNN.Autoregressive.quadraticPhase_not_zeroHead",
    "RigorousNN.Autoregressive.oneHead_transformer_volumeLaw_exceeds_mps",
    "RigorousNN.Autoregressive.oneHead_transformer_volumeLaw_exceeds_linearRNN",
    "RigorousNN.Autoregressive.stabilizerHead_eval",
    "RigorousNN.Autoregressive.parityPhaseReadout_digits",
    "RigorousNN.Autoregressive.stabilizer_exact_oneHead_parityPhase_transformer",
    "RigorousNN.Autoregressive.stabilizerLinearHead_eval",
    "RigorousNN.Autoregressive.stabilizer_exact_oneHead_linear_transformer",
    "RigorousNN.Autoregressive.stabilizer_exact_oneHead_transformer",
    "RigorousNN.Autoregressive.realMat_sum",
    "RigorousNN.Autoregressive.ctrlState_openMPS",
    "RigorousNN.Autoregressive.openMPS_exact_relu",
    "RigorousNN.Autoregressive.periodicMPS_exact_relu",
    # Chapter 8: A library of composable layers
    "RigorousNN.NN.leakyRelu_eq_relu",
    "RigorousNN.NN.isSigmoidal_sigmoid",
    "RigorousNN.NN.tanh_eq_sigmoid",
    "RigorousNN.NN.isSigmoidal_tanh",
    "RigorousNN.NN.abs_softplus_sub_relu_le",
    "RigorousNN.NN.softmax_sum",
    "RigorousNN.NN.softmax_add_const",
    "RigorousNN.NN.softmax_two",
    "RigorousNN.NN.continuous_softmax",
    "RigorousNN.NN.layerNorm_add_const",
    "RigorousNN.NN.continuous_layerNorm",
    "RigorousNN.NN.Layer.continuous_eval",
    "RigorousNN.NN.Layer.eval_dense_seq_dense",
    "RigorousNN.FNN.logistic_uat",
    "RigorousNN.NN.Layer.isCPWA_eval_relu",
    "RigorousNN.NN.Layer.isCPWA_scalar",
    "RigorousNN.FNN.relu_sawtooth_error",
    "RigorousNN.NN.Layer.width_le_numNeurons",
    "RigorousNN.FNN.mem_fnnSpace_iff",
    "RigorousNN.FNN.exists_shallow_of_mem_fnnSpace",
    "RigorousNN.NN.AttentionHead.attendLinear_congr",
    "RigorousNN.NN.AttentionHead.attendLinear_perm",
    "RigorousNN.Autoregressive.CausalTransformerQS.context_apply",
    "RigorousNN.Autoregressive.CausalTransformerQS.eval_eq_prod_condAmp",
    "RigorousNN.Autoregressive.CausalLinearTransformerQS.eval_eq_prod_condAmp",
    "RigorousNN.NN.AttentionHead.sum_weight",
    "RigorousNN.NN.AttentionHead.attend_congr",
    "RigorousNN.NN.AttentionHead.attend_uniform",
    "RigorousNN.NN.AttentionHead.attend_perm",
    "RigorousNN.NN.FlashState.Represents.step",
    "RigorousNN.NN.FlashState.Represents.output_eq",
    "RigorousNN.NN.FlashState.exp_le_one_of_ref_ge",
    "RigorousNN.NN.FlashState.Represents.norm_le_card",
    "RigorousNN.NN.FlashState.Represents.one_le_norm",
    "RigorousNN.NN.flashFold_represents",
    "RigorousNN.NN.flashFold_output",
    "RigorousNN.NN.FlashState.Represents.ref_add_log_norm",
    "RigorousNN.NN.logSumExp_biUnion",
    "RigorousNN.NN.softAvg_biUnion",
    "RigorousNN.NN.AttentionHead.attend_eq_split",
    "RigorousNN.NN.AttentionHead.flashAttend_eq_attend",
    "RigorousNN.NN.AttentionHead.flashAttend_eq_attend_causal",
    "RigorousNN.NN.standardTraffic_eq",
    "RigorousNN.NN.flash1Traffic_eq",
    "RigorousNN.NN.flash2Traffic_eq",
    "RigorousNN.NN.flash2Traffic_lt_flash1Traffic",
    "RigorousNN.NN.flash2Traffic_le_standardTraffic_iff",
    "RigorousNN.NN.flash2Traffic_le_standardTraffic",
    "RigorousNN.NN.flash2Traffic_le_keyValue",
    "RigorousNN.NN.blockMatmulFlops_eq",
    "RigorousNN.NN.standard_comm_div_matmul",
    "RigorousNN.NN.flash2_comm_div_matmul",
    "RigorousNN.NN.flash2_comm_le_matmul_iff",
    "RigorousNN.Benchmarks.FlashAttention.standardRatio_eq",
    "RigorousNN.Benchmarks.FlashAttention.blockedRatio_eq",
    "RigorousNN.Benchmarks.FlashAttention.standard_model_le_overhead_hd64",
    "RigorousNN.Benchmarks.FlashAttention.standard_model_le_overhead_hd128",
    "RigorousNN.Benchmarks.FlashAttention.standard_overhead_inverse_headDim",
    "RigorousNN.Benchmarks.FlashAttention.blocked_model_gt_overhead_hd64",
    "RigorousNN.Benchmarks.FlashAttention.blocked_model_gt_overhead_hd128",
    "RigorousNN.Benchmarks.FlashAttention.flash_memory_doubles",
    "RigorousNN.Benchmarks.FlashAttention.flash_runtime_quadruples",
    "RigorousNN.Benchmarks.FlashAttention.fa3Ablation_consistent",
    "RigorousNN.NN.SeqLayer.eval_causal",
    "RigorousNN.NN.SeqLayer.eval_perm",
    "RigorousNN.Autoregressive.tableHead_attend",
    "RigorousNN.Autoregressive.tableHead_attendLinear",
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


def blueprint_declarations() -> list[str]:
    """Keep the audit in sync with the statements and constructions in the blueprint."""
    names = []
    for path in sorted((ROOT / "blueprint/src/chapter").glob("*.tex")):
        for group in re.findall(r"\\lean\{([^}]+)\}", path.read_text()):
            for value in group.split(","):
                name = value.strip()
                if not re.fullmatch(r"RigorousNN(?:\.[\w']+)+", name):
                    raise ValueError(f"Invalid project declaration in {path.name}: {name!r}")
                names.append(name)
    return names


def public_theorem_audit() -> str:
    """Check the transitive axioms of every public theorem in the project namespace."""
    allowed = ", ".join("`" + name for name in sorted(ALLOWED))
    return """
open Lean Elab Command in
run_cmd
  let env ← getEnv
  let allowed := [ALLOWED_NAMES]
  let mut checked : Nat := 0
  for (name, info) in env.constants.toList do
    if (`RigorousNN).isPrefixOf name && info.isTheorem then
      for dependency in ← collectAxioms name do
        unless allowed.contains dependency do
          throwError "{name} depends on unapproved axiom {dependency}"
      checked := checked + 1
  if checked == 0 then throwError "No public RigorousNN theorem was found."
  logInfo m!"Audited the transitive axioms of {checked} public RigorousNN theorems."
""".replace("ALLOWED_NAMES", allowed)


def main() -> int:
    declarations = list(dict.fromkeys([*DECLARATIONS, *blueprint_declarations()]))
    source = "import RigorousNN\nimport Lean.Util.CollectAxioms\n" + "\n".join(
        f"#print axioms {name}" for name in declarations
    ) + "\n" + public_theorem_audit()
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
    print(f"Axiom audit passed ({len(declarations)} named declarations): only standard foundational axioms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
