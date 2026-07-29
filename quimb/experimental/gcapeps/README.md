# Experimental GCAPEPS carrier

Status: qubit-only Phase 3 engineering carrier with two explicit
multi-site paths on NumPy complex128: the default exact, untruncated
tree-routed coherent-PEPO construction and an opt-in Quimb-native simple-update
compilation for Hermitian signed-Pauli rotations. The native path can truncate
and emits local split diagnostics only. This package is not a canonical Record
backend, a qutrit/prime-\(d\) implementation, a generic truncation
certificate, or efficiency evidence.

The state invariant is

\[
|\psi\rangle=C|\phi(A)\rangle ,
\]

where \(C\) is an optional Stim or SDIM-qubit Clifford frame and \(A\) is a
persistent Quimb `CircuitPEPSSimpleUpdate` residual.

- A physical Clifford \(F\) is routed as \(C\leftarrow FC\); the PEPS is not
  touched.
- A physical signed-Pauli rotation is pulled back as
  \(Q=C^\dagger P C\), then applied coherently as
  \(\cos(\theta/2)I-i\sin(\theta/2)Q\).
- Multi-site rotations default to `pauli_rotation_strategy="exact_tree"`.
  The opt-in `"native_simple_update"` strategy compiles local basis changes,
  raw graph-edge SWAP/CNOT gates, one signed root `RZ`, and exact reverse
  uncomputation. The full graph, site order, route, raw-gate transcript, and
  digest are bound; execution recompiles and requires exact plan equality.
  Generic `CoherentPauliSum` updates never enter this specialized path and
  remain on the exact tree lowerer.
- Before each native two-site split, an uncapped shadow is replayed from the
  same owned candidate pre-state. Its full and kept singular spectra determine
  whether `max_bond`, relative cutoff, both, or neither reduced the local bond,
  and whether the removed squared weight is positive. The shadow is discarded;
  its ledger is explicitly not a whole-state, accumulated, measurement, or
  Record error bound. Native split factors never update the theorem Eq. (17)
  PEPO/refactor construction ledger.
- `CoherentPauliSum` retains finite complex amplitudes and signed Pauli phases,
  combines duplicate bodies with stable summation, and removes only exact
  structural zeros. Its terms are never sampled or applied sequentially.
- For a canonical rank-\(r\) sum, a deterministic tree connects the local
  dependence set. Only tree edges receive a term-label bond. The production
  lowerer contracts each local PEPO block into the owned raw PEPS and uses
  Quimb's gauge-aware multibond fusion, giving \(D'_e=rD_e\) on routed edges
  and \(D'_e=D_e\) elsewhere before any compression.
- Existing Vidal gauges are extended as
  \(g'_e(i,\alpha)=g_e(i)\) on routed edges and are unchanged off-tree. This is
  an exact representation rule, not a claim that the resulting gauges are an
  optimal PEPS environment or canonical form. Successful updates therefore
  emit `gauge_certification="representation_only"`. The post-lowering
  validator compares the realized arrays against caller-owned pre-lowering
  values, so a same-size gauge-value mutation is not accepted as valid merely
  because its metadata is consistent.
- The carrier and lowerer reject non-NumPy state tensors, `complex64`, real
  tensors, 32-bit gauges, NumPy `complex64` coefficients, and NumPy `float32`
  angles without silently widening them. Dense audits also require a genuine
  complex128 result.
- Every exact tree coherent update freezes the route, adapter revision, active
  rank,
  per-edge dimensions, gauge sizes, configured cutoff, and the fact that no
  truncation or compression was applied. Edge rows keep three meanings
  separate: the PEPO-only Eq. (17) product, a refactor operator-Schmidt
  product, and their total product. The current tree-PEPO path has no
  nonidentity refactor and therefore enforces a refactor factor of exactly one;
  this bookkeeping is not a Theorem-2 refactor implementation. Separate
  resource guards cover both the PEPO-only and total products.
- For every production tree lowering at most 10 qubits, the carrier compares
  the complete post-lowering complex128 vector with
  `operator.to_dense() @ pre_lowering_vector` before commit. The update records
  the phase- and scale-sensitive maximum-amplitude and L2 errors. Their
  numerical limits use coefficient-L1 and pre-state max/L2 backward scales, so
  a near-zero result from coherent cancellation is not misclassified as a
  construction error. Above 10 qubits it records
  `not_checked_above_exact_small_ceiling` and relies only on the structural
  validator. This checks the operator action on the current residual state,
  not operator equality. It is derived from the same coherent-Pauli IR and is
  not an independent oracle. Three fixed exact-small full-basis fixtures instead
  reconstruct every computational-basis column against an independently written
  test-side bitwise Pauli-sum action.
- The numerical-only construction ledger records per-site operator and state
  elements, predicted and observed tensor sizes, logical complex128 payload
  bytes, dtype, and backend. General nonunitary sums also receive an exact
  full-overlap nonzero-state check before commit; Pauli rotations use their
  algebraic unitary certificate.
- The separate `evaluate_exact_state_metrics` acceptance helper compares two
  complete complex128 vectors using maximum amplitude error, relative norm
  error, and normalized squared fidelity. Its serializable record binds the
  coordinate, caller-declared identities, and vector hashes, but supplies no
  acceptance band and does not prove reference independence. Its norm is
  scale-stable, and any tolerance-sized fidelity clipping is recorded.
- `build_global_direct_sum_reference` is a debug-only comparator. It produces
  the same small-system amplitudes while growing all matching graph bonds and
  is never a production fallback.
- `QuimbPEPSCarrier.fork_measure_reset_z` provides a separate exact-small,
  frame-free mechanics slice. It computes each Born mass by full overlap,
  applies \(|0\rangle\langle b|/\sqrt{p_b\langle\psi|\psi\rangle}\) to an
  independent branch, and leaves the parent unchanged.

The native-path suite additionally reconstructs a complete two-site operator,
checks a signed remote rotation through two dirty router sites, keeps exact-tree
as the default, and uses a non-claim-bearing two-qubit pilot to prove that cap
and relative-cutoff controls can remove a positive local singular-value tail.
It also corrupts hashes, step order, cause, configuration, spectrum, counts,
and dtype, and verifies atomic failure. These tests establish the implemented
finite construction and local ledger semantics, not generic PEPS faithfulness.

The Phase 3 suite covers 2x2 and 2x3 graphs, disconnected operator support,
loop/off-tree bonds, complex coefficients, signed Y phases, tiny nonzero terms,
custom site order, nontrivial gauges, continued native gates, disconnected
graph failure, state annihilation, resource guards, a dense-correct global
bond-growth mutation, a bond-correct amplitude corruption, and a pairwise-
distinct gauge fixture that distinguishes `(old_bond, term_label)` from the
reversed fused layout. Its full-basis group contains one two-qubit baseline and
two four-site adversarial fixtures: one has a common nonidentity factor at a
routing vertex in `T \ W` and a degree-two coefficient-bearing root; the other
has a single-root tree and common nonidentity factors at every site outside the
tree. Together they give finite operator-level witnesses for the three reviewed
Lemma-3 repairs. `gcapeps_clause` and the stricter
`gcapeps_full_basis_clause` are checked separately on an unfiltered complete
experimental collection. Focused or selector-filtered runs still validate
marker syntax and names but do not claim complete witness coverage. Marker
coverage is a test-maintenance contract, not proof of a theorem clause. The bitwise
helper is independent of the production dense-operator builder, not an
independent scientific ground truth. These are fixed construction tests, not
generic equivalence, runtime, or accuracy benchmarks.

The ordinary test environments install Stim 1.16.0 as a required dependency,
so missing Stim fails rather than skipping the GCAPEPS suite. The isolated
`gcapeps-sdim` bootstrap requests SDIM 1.3.3 and Stim 1.16.0. Its explicitly
invoked nine-test frame differential passed in the observed environment. The
bootstrap is not a transitive dependency lock, commit binding, or byte
attestation, and the bounded differential does not claim randomized,
end-to-end carrier, generalized-qudit, or leakage-qutrit acceptance.

Repeated routed updates can still grow a bond under the PEPO-only Eq. (17)
ledger as
\(D_e^{(m)}\le D_e^{(0)}\prod_{t:e\in T_t}r_t\), which may be exponential.
The separate total resource product is the PEPO product times the cumulative
refactor operator-Schmidt product; the latter is exactly one in the current
no-refactor fork. Generic exact PEPS contraction remains hard. Finite-bond
truncation,
measurement--reset--Record correctness, non-Markovian baths, matched plain-PEPS
runtime, path-budgeted generic contraction, and live prime-\(d\) SDIM
acceptance remain separate phases.

See `docs/gcapeps_implementation_outline.md` for the phased implementation and
acceptance plan.
