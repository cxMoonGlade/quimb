# Experimental GCAPEPS carrier

Status: qubit-only Phase 3 engineering carrier with exact, untruncated
tree-routed coherent Pauli sums on a NumPy-complex128 path. This package is not a
canonical Record backend, a qutrit/prime-\(d\) implementation, or efficiency
evidence.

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
- Every coherent update freezes the route, adapter revision, active rank,
  per-edge dimensions, cumulative routed-rank products, gauge sizes,
  configured cutoff, and the fact that no truncation or compression was
  applied. Its numerical-only construction ledger records per-site operator
  and state elements, predicted and observed tensor sizes, logical complex128
  payload bytes, dtype, and backend. General nonunitary sums also receive an
  exact full-overlap nonzero-state check before commit; Pauli rotations use
  their algebraic unitary certificate.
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

The Phase 3 suite covers 2x2 and 2x3 graphs, disconnected operator support,
loop/off-tree bonds, complex coefficients, signed Y phases, tiny nonzero terms,
custom site order, nontrivial gauges, continued native gates, disconnected
graph failure, state annihilation, resource guards, and a dense-correct global
bond-growth mutation. These are construction tests, not runtime or accuracy
benchmarks.

The ordinary test environments install Stim 1.16.0 as a required dependency,
so missing Stim fails rather than skipping the GCAPEPS suite. The isolated
`gcapeps-sdim` bootstrap requests SDIM 1.3.3 and Stim 1.16.0. Its explicitly
invoked nine-test frame differential passed in the observed environment. The
bootstrap is not a transitive dependency lock, commit binding, or byte
attestation, and the bounded differential does not claim randomized,
end-to-end carrier, generalized-qudit, or leakage-qutrit acceptance.

Repeated routed updates can still grow a bond as
\(D_e^{(m)}\le D_e^{(0)}\prod_{t:e\in T_t}r_t\), which may be exponential.
Generic exact PEPS contraction remains hard. Finite-bond truncation,
measurement--reset--Record correctness, non-Markovian baths, matched plain-PEPS
runtime, path-budgeted generic contraction, and live prime-\(d\) SDIM
acceptance remain separate phases.

See `docs/gcapeps_implementation_outline.md` for the phased implementation and
acceptance plan.
