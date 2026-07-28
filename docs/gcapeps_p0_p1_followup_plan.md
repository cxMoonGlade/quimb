# GCAPEPS P0/P1 follow-up plan

Status: implementation plan, not acceptance evidence.

Scope: the experimental GCAPEPS work in this Quimb fork. This document does
not register an ECS service, complete the hybrid measurement instrument, or
make an efficiency claim.

## 1. Repository and ownership boundary

The parent ECS repository and this Quimb fork are two separate implementation
lanes.

- The Quimb fork owns the experimental Clifford frame, coherent Pauli
  intermediate representation, tree-routed PEPO lowerer, and Quimb carrier.
- The ECS repository retains its own CAPEPS prototype, service registry,
  Record contracts, scientific acceptance, and release process.
- A change or acceptance result in this fork does not silently update the ECS
  service or inherit authority from it.
- The pristine upstream Quimb checkout remains an external comparison input.
  GCAPEPS adaptors and tests belong in this fork, not in that pristine
  checkout.
- Future exchange between the lanes should use frozen neutral fixtures and
  versioned result artifacts rather than importing evaluator-only ECS state
  into this carrier.

The exact Phase 0--3 construction remains the current reportable slice. Phase
4 and later phases remain future work under the gates in
`docs/gcapeps_implementation_outline.md`.

## 2. P0 dispositions

### 2.1 Stim

Stim is the accepted qubit Clifford-frame owner. The ordinary GCAPEPS test
environment must install Stim explicitly; a passing suite in which all
GCAPEPS tests were skipped is not acceptance.

The separate SDIM bootstrap in `environment-gcapeps-sdim.yml` also installs
`stim==1.16.0`, because the live differential compares SDIM generator updates
against the common signed Stim tableau interface.

### 2.2 Two implementation lanes

No ECS integration is required for the Quimb-fork course-project result.
Reports must identify which lane produced each result and the exact Quimb-fork
revision used.

### 2.3 Phase 4

Hybrid measurement, reset, cross-round branch state, and terminal Record
folding remain Phase 4. They are not prerequisites for reporting the Phase 3
tree construction.

Phase 4 must eventually add:

1. pulled projector/Kraus operators as coherent PEPO updates;
2. immutable-parent branching and raw unnormalized branch masses;
3. normalization of positive branches only;
4. reset in the correct physical/frame order;
5. absolute measurement-column history across rounds; and
6. terminal-only Record folding with mass and independent-oracle checks.

This work needs its own scientific closure and preregistered acceptance. The
current local measure-reset mechanics cannot be relabeled as that complete
instrument.

## 3. P1 numerical contract

### 3.1 Complex128-only carrier

The scientific NumPy path now accepts only `complex128` PEPS tensors,
operator blocks, and dense audit vectors. It rejects `complex64`, real,
non-NumPy, and conversion-downgraded data without casting it back. Vidal gauges
must be NumPy `float64` or `complex128`; NumPy coefficients and angles reject
`complex64` and `float32` rather than silently widening them. Python numeric
scalars and NumPy `float64`/`complex128` scalars remain supported. This is a
correctness and provenance rule, not evidence that double precision eliminates
conditioning or contraction error.

### 3.2 Standard metrics and resource ledger

Each tree-routed coherent update now reports these construction fields without
using them to claim efficiency:

- dtype and array backend;
- site count, declared term count, active term count, union support, and
  dependence set;
- route root, route vertices, route edges, and off-tree edges;
- per-edge state bond before and after, operator bond, and construction bound;
- separate PEPO rank factor, refactor operator-Schmidt factor, PEPO-only
  cumulative product, refactor cumulative product, and combined total product;
- maximum bond before and after;
- local operator element count and configured element limit;
- total PEPS tensor elements and bytes before and after;
- gauge strategy, gauge dimension, finite-value status, and conditioning
  status;
- whether truncation, compression, smudging, or approximate contraction was
  used; and
- candidate norm-squared plus the certificate or contraction used to establish
  non-annihilation.

The implemented ledger additionally records per-site operator elements,
state elements before/predicted/observed, logical complex128 payload bytes,
and three edge-resource accounts. `routed_rank_product_*` retains its Eq. (17)
PEPO-only meaning; refactor operator-Schmidt products are separate; the total is
their product. The current fork has no nonidentity refactor, so every new
refactor factor is exactly one and does not claim Theorem-2 acceptance.
Successful updates explicitly record gauge finite status, conditioning as not
evaluated, and false flags for compression, smudging, and approximate
contraction. The validator independently recomputes route membership, bond
growth, routed degree, local operator size, candidate tensor growth, and each
product identity, binds caller-owned resource policy and prior products, and
binds the caller-owned pre-lowering gauge arrays to the exact routed rule
\(g'_e=g_e\otimes\mathbf1_r\) and the exact off-tree identity rule rather than
accepting size metadata or a self-consistent ledger. Every production tree
lowering at most 10 qubits also records a phase- and scale-sensitive complete
vector comparison for the dense operator action on the current residual state.
Its coefficient-L1 and pre-state max/L2 backward scales remain stable under
coherent cancellation. Above 10 it explicitly records that this state-action
check was unavailable. It is not an independent operator-equality oracle.
Contraction-path FLOPs, largest intermediate, peak live elements, elapsed time,
and peak resident memory belong to the budgeted generic-nonunitary work in
Section 4 and are not yet emitted.

The independent `evaluate_exact_state_metrics` helper records, for two complete
one-dimensional complex128 vectors in a caller-declared coordinate:

\[
\epsilon_\infty
=
\max_x |\psi_{\mathrm{candidate}}(x)-\psi_{\mathrm{reference}}(x)|,
\]

\[
\epsilon_N
=
\frac{\left|\|\psi_{\mathrm{candidate}}\|_2
-\|\psi_{\mathrm{reference}}\|_2\right|}
{\max(\|\psi_{\mathrm{reference}}\|_2,\epsilon_{\mathrm{num}})},
\]

and normalized squared fidelity

\[
F
=
\frac{|\langle\psi_{\mathrm{reference}}|
\psi_{\mathrm{candidate}}\rangle|^2}
{\langle\psi_{\mathrm{reference}}|\psi_{\mathrm{reference}}\rangle
 \langle\psi_{\mathrm{candidate}}|\psi_{\mathrm{candidate}}\rangle}.
\]

Amplitude error is the primary exact-construction check. Fidelity is retained
as a scale-insensitive secondary metric and cannot hide an incorrect branch
mass or normalization. The frozen serializable record also contains both norms,
vector length, vector hashes, caller-declared reference/candidate identities,
precision, and epistemic class. It deliberately has no acceptance band or pass
verdict, and the caller-declared reference identity is not proof of
independence. Norms and normalized overlap vectors use scaled evaluation to
avoid squaring or division overflow/underflow, including at subnormal scale.
Fidelity roundoff within the shared numerical tolerance is clipped to
\([0,1]\) with the correction recorded; a larger excursion fails closed.

Runtime, memory, FLOP estimates, and bond dimensions are engineering
observables until Phase 8 supplies a matched comparator.

## 4. Generic nonunitary coherent sums

The current generic nonunitary path needs an exact nonzero-state check, but a
generic exact PEPS norm contraction can be intractable. P1 should therefore
make exact contraction budgeted and fail closed rather than silently
substitute a local or approximate norm.

### 4.1 Proposed transaction

1. Canonicalize the coherent Pauli sum without a floating structural-zero
   threshold.
2. Build and validate the routed update on an independently owned candidate.
3. Accept an algebraic certificate when the operation belongs to a separately
   validated non-annihilating class, such as a unitary Pauli rotation.
4. Otherwise prepare a full-overlap contraction plan for the candidate norm.
5. Reject before contraction if the declared exact budget is exceeded.
6. Execute the exact contraction only within that budget.
7. Require a finite, real, strictly positive norm-squared.
8. Commit the candidate atomically only after every tensor, gauge, bond, and
   norm check passes.

Budget refusal leaves the original carrier byte- and revision-unchanged. It is
reported as `UNAVAILABLE_EXACT_CONTRACTION_BUDGET`, not as a zero state,
successful update, or approximate result.

### 4.2 Budget fields

The first bounded implementation should expose explicit caps for:

- number of sites allowed in a dense audit;
- maximum elements in any local routed operator;
- maximum total PEPS tensor elements and bytes;
- maximum bond dimension and optional product/log-bond-volume diagnostic;
- maximum path-estimated FLOPs;
- maximum path-estimated largest intermediate and peak bytes; and
- an isolated-worker wall-time and memory ceiling for claim-bearing runs.

A planning estimate is not a hard runtime guarantee. Hard timeout and memory
enforcement require a fresh worker process. An in-process library call should
not claim that its estimate enforced those two limits.

### 4.3 Acceptance

- exact-small generic sums agree with an independently written dense
  complex128 oracle in amplitude and norm;
- one operator that annihilates the current state is rejected atomically;
- one valid operator immediately below each budget cap commits;
- one valid operator immediately above each cap refuses without contraction;
- deliberate approximate/local-norm substitution is detected; and
- refusal, contraction failure, and nonfinite output cannot mutate the parent.

This makes a bounded exact path. It does not make generic PEPS contraction
efficient.

## 5. Isolated live SDIM acceptance

### 5.1 Environment boundary

`environment-gcapeps-sdim.yml` is a convenience bootstrap for a separate
`gcapeps-sdim` Conda environment. It pins:

- Python 3.12.13;
- Stim 1.16.0; and
- SDIM 1.3.3;

and installs the current Quimb fork as an editable checkout.

It is deliberately not described as a lock. Transitive distributions can
change, editable installation does not bind a Git commit, and the file does
not attest wheel bytes. Every live report must separately record at least:

- `git rev-parse HEAD` and dirty status for this fork;
- Python executable and prefix;
- complete installed distribution versions;
- Stim and SDIM distribution versions and import origins;
- `pip check`; and
- a hash of the emitted differential report.

The environment must not be added to canonical ECS acceptance. It is a
fork-local optional-backend acceptance lane.

### 5.2 Live differential

The dedicated live suite must require SDIM. It must not use
`pytest.importorskip` and must fail if `sdim_backend_status()` is unavailable
or does not report version 1.3.3.

This suite now lives at `tests/live_gcapeps_sdim.py`, outside default pytest
collection. In the isolated environment its explicit current run passes all
nine tests; a release report must rerun it against the committed revision.
The current bounded slice covers:

- complete tableau equality after every prefix in one frozen three-qubit
  sequence spanning `I`, `H`, `S`, `S_DAG`, `X`, `Y`, `Z`, `CX`, `CZ`, and
  `SWAP`;
- exhaustive public pullback equality for every Pauli body and phase
  \(\pm1,\pm i\) at widths 1--3 after fixed final frames;
- frame-copy isolation; and
- atomic rejection of `M`, `SQRT_X`, and an out-of-range target.

The current pytest result establishes zero observed assertion mismatches for
those enumerated cases. It does not emit a versioned mismatch-count report.

### 5.3 Future live-acceptance extension

The fuller optional-backend acceptance lane must additionally compare a
`StimCliffordFrame` and an `SdimCliffordFrame` across:

- all single-qubit mappings: `I`, `H`, `S`, `S_DAG`, `X`, `Y`, and `Z`;
- ordered two-qubit mappings: `CX`/`CNOT`, `CZ`, and `SWAP`;
- noncommuting fixed sequences and fixed-seed random sequences;
- complete signed tableau generators; and
- exhaustive Pauli pullbacks for small widths, including the phases
  \(+1,-1,+i,-i\).

The suite must also check:

- copy and branch isolation;
- transactional rejection of measurements, resets, noise, non-Clifford
  instructions, malformed pairs, and out-of-range targets;
- revision counters after success and failure; and
- identical pulled-term ledgers and physical dense states when the two frames
  drive the same small GCAPEPS coherent updates.

Tableau, phase, and pullback mismatch counts must be exactly zero. Small dense
state comparisons use the complex128 amplitude and norm metrics in Section 3.

Even the completed extension would accept only the `dimension=2` bridge. It
would not accept a qutrit residual, leakage, generalized prime-\(d\)
instrument, or SDIM composite-\(d\) solver.

## 6. Gauge status after tree lowering

### 6.1 Current exact rule

On a routed edge, the Phase 3 lowerer keeps

\[
g'_e=g_e\otimes\mathbf 1_r.
\]

This is an exact representation rule for the fused state/term-label bond. It
does not assert that \(g'_e\) is a canonical spectrum, a converged
simple-update environment, or an optimal truncation basis.

The default exact lane should retain this gauge and emit:

```text
gauge_strategy = extend_raw_vidal_gauge_over_term_label
gauge_certification = representation_only
gauge_reconditioned = false
```

No automatic equilibration should occur during the exact tree transaction.
In particular, neither a nonzero smudge nor an implicit finite-bond
compression may be hidden inside the update.

### 6.2 Future opt-in transactional reconditioning

Gauge reconditioning is a separate future operation:

1. copy the complete carrier, gauge arrays, and caches;
2. record the pre-operation absorbed state and per-edge dimensions;
3. reject unsafe inversion without deleting or rounding tiny nonzero gauge
   entries;
4. run an explicitly configured untruncated, zero-smudge simple-gauge
   iteration on the candidate only;
5. record iteration count and maximum singular-value change;
6. require finite tensors and gauges, identical graph and bond dimensions, and
   no cutoff or compression;
7. for exact-small systems, compare the complete pre/post complex128 vectors;
   and
8. commit atomically only if every gate passes.

An exact-zero outer gauge can make zero-smudge inversion nonfinite. That case
must retain the representation-only gauge or refuse reconditioning. It must
not be repaired by silently replacing zero with a floating floor.

If smudging, D2BP/L2BP, cluster environments, or finite-bond compression is
used, the result enters the approximate Phase 5 lane. Iterative convergence or
a small gauge change is a conditioning diagnostic, not a proof of a global
PEPS canonical form or Record accuracy.

## 7. Phase 8 matched plain-PEPS comparison

The performance comparison remains future work after the physical
instrument, approximation policy, and accuracy gates are frozen.

Plain PEPS and GCAPEPS must use the same:

- Quimb revision and numerical kernels;
- graph, initial state, physical circuit, noise instance, and measurement
  schema;
- complex128 dtype and device;
- state-bond and contraction/environment-bond search spaces;
- optimizer/search budget, timeout, OOM policy, warmup, and process isolation;
- branch enumeration or sampling evidence class; and
- held-out accuracy gate.

GCAPEPS timing includes tableau updates, signed pullback, tree routing, PEPO
lowering, contraction, reconditioning/compression if enabled, branching,
measurement/reset, and any terminal aggregation. Plain PEPS timing includes
the corresponding physical work rather than receiving preprocessed GCAPEPS
operators for free.

The primary comparison is matched-accuracy held-out runtime. Secondary
engineering metrics are peak resident/device memory, peak and per-edge bond
dimension, contraction count, estimated FLOPs/largest intermediate, and
failure/timeout rate.

Required controls include:

- Clifford-only circuits;
- frame-disabled execution of the same physical channel;
- coherent-zero/null residual;
- coherent versus explicitly named twirled channels; and
- deliberate phase, order, routing, normalization, reset, and cache
  corruptions.

Until that protocol is executed, the fork may report exact representability
and construction metrics but not that GCAPEPS is faster, uses smaller bonds in
general, or contracts efficiently.

## 8. Execution order

Completed in the current engineering phase:

1. enforce complex128, add audit-checked construction resource guards, and add
   the strict exact-state metric record;
2. create the isolated live SDIM environment; and
3. run the bounded no-skip Stim--SDIM qubit frame differential.

Remaining order:

1. add budgeted exact generic-nonunitary validation;
2. extend the live SDIM lane with randomized, rejection, and end-to-end
   carrier-state cases plus a versioned report;
3. keep \(g\otimes\mathbf1_r\) as the exact default and prototype
   reconditioning only behind an explicit opt-in;
4. perform Phase 4 only after its theory and acceptance packet is ready; and
5. defer the matched plain-PEPS experiment to Phase 8.

Each step may strengthen only its own declared evidence class.
