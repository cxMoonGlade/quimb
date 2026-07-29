# GCAPEPS on Quimb: implementation outline

Status: implementation plan plus Phase 0--3 exact-mechanics slices. This
document is an engineering map, not an efficiency or scientific faithfulness
result.

## 1. Target representation

For a surviving history \(h\), keep

\[
\mathcal X_h =
\left(
C_h,\,
A_h,\,
\log w_h,\,
h,\,
\ell_h,\,
r_h,\,
m_h
\right),
\qquad
|\Psi_h\rangle=C_h|\phi(A_h)\rangle .
\]

- \(C_h\): Clifford frame, initially Stim; an SDIM qubit adapter is optional.
- \(A_h\): persistent Quimb PEPS residual.
- \(w_h\): cumulative Born and classical-transition mass.
- \(h\): raw outcomes in absolute measurement-column order.
- \(\ell_h\): qubit-index to Quimb-site map.
- \(r_h\): round, operation, and future Record cursors.
- \(m_h\): optional branch-local classical memory or persistent quantum bath.

The PEPS should carry only state information that cannot be represented
exactly and cheaply by the frame. It must not carry every Clifford gate merely
because the underlying carrier can.

## 2. Operation classification

| Physical operation | Frame action | PEPS action | Branch action |
| --- | --- | --- | --- |
| Clifford unitary \(F\) | \(C\leftarrow FC\) | none | none |
| sampled Pauli Kraus branch | left-compose Pauli | none | multiply path mass |
| coherent non-Clifford \(U\) | pull back each signed Pauli | one coherent operator sum | none |
| general Kraus \(K_a\) | pull back its Pauli expansion | one coherent operator sum per \(a\) | fork by \(a\) |
| Pauli measurement | pull back signed projector | projector sum | fork by outcome |
| reset | conditional frame update and/or local map | normalized branch map | retain raw outcome |

A Pauli twirl is a different physical channel. It can be a named comparison,
but it cannot replace the coherent GCAPEPS route.

## 3. Core algebra and correctness invariant

### 3.1 Clifford route

\[
F C|\phi\rangle=(FC)|\phi\rangle .
\]

The update changes the frame only. Tests must compare PEPS tensor data, gauge
data, gate count, and bond dimensions before and after the route.

### 3.2 Non-Clifford route

For a local operator,

\[
U=\sum_{\alpha=1}^{r}c_\alpha P_\alpha ,
\qquad
c_\alpha=\frac{\operatorname{Tr}(P_\alpha^\dagger U)}{2^k}.
\]

Signed pullback gives

\[
C^\dagger P_\alpha C
=\eta_\alpha\widetilde P_\alpha ,
\]

and therefore

\[
U C|\phi\rangle
=
C\left(
\sum_\alpha c_\alpha\eta_\alpha\widetilde P_\alpha
\right)|\phi\rangle .
\]

The coefficients and Clifford phases are complex amplitudes. Applying terms
sequentially would compute a product; independently sampling them would
compute a twirl. Both are wrong for this route.

The first special case was a signed-Pauli rotation:

\[
R_P(\theta)
=
\exp\left(-i\theta P/2\right)
=
\cos(\theta/2)I-i\sin(\theta/2)P .
\]

One-site rotations retain the dense local path. Multi-site rotations default
to the exact tree-routed PEPO construction in Section 6. Hermitian signed-Pauli
rotations can instead opt into the graph-local Quimb-native path in Phase 3b;
generic coherent Pauli sums always remain on the exact tree construction. Their
terms remain complex amplitudes throughout.

### 3.3 Measurement and reset

For a physical Pauli measurement,

\[
\Pi_b(P)=\frac{I+(-1)^bP}{2},
\qquad
\widetilde\Pi_b
=
\frac{I+(-1)^bC^\dagger PC}{2}.
\]

The hybrid implementation must eventually apply
\(\widetilde\Pi_b\) as one coherent PEPO and derive the conditional mass from
raw parent and child norms.

The currently implemented frame-free Quimb mechanics slice uses local
computational-basis measure-reset:

\[
A_b=|0\rangle\langle b|,
\qquad
p_b=\frac{\|A_b|\psi\rangle\|^2}{\langle\psi|\psi\rangle},
\qquad
|\psi_b\rangle=
\frac{A_b|\psi\rangle}
{\sqrt{p_b\langle\psi|\psi\rangle}} .
\]

Each outcome starts from an independent circuit copy. Full-overlap
contraction is labeled `full_overlap_exact`; no cluster approximation is
reported as exact. Both outcome masses are read directly from the diagonal of
one shared unnormalized local density matrix. They are not reconstructed as
`(norm +/- <Z>) / 2`, which would cancel rare positive outcomes. A positive
probability is never floored to zero, and a negative numerical mass fails
closed rather than being relabeled as a structural zero.

## 4. Fork and provenance boundary

The immutable baseline is:

```text
external/baselines/quimb
commit 3c89529fe0a3487133a3928201691161e110abdf
```

The editable copy is:

```text
external/forks/quimb-gcapeps
branch gcapeps-carrier
```

The copy was made with `git clone --no-hardlinks`. Its `upstream` remote has a
disabled push URL. The original baseline remains the plain-PEPS comparator.

New work begins under `quimb/experimental/gcapeps/`; Quimb's stable tensor API
is not changed during the prototype phase.

## 5. Package map

Current:

```text
quimb/experimental/gcapeps/
├── _numerics.py   # shared fail-closed c128/f64 scalar guards
├── pauli.py       # backend-neutral signed qubit words and local matrices
├── coherent.py    # coherent Pauli-sum IR and exact canonicalization
├── frame.py       # CliffordFrame, Stim frame, optional SDIM qubit bridge
├── carrier.py     # persistent CircuitPEPSSimpleUpdate residual and branches
├── routing.py     # deterministic dependence-set tree routing
├── pepo.py        # exact tree PEPO fusion and per-edge validation
├── resources.py   # exact-shape guards and construction ledger
├── metrics.py     # complete-vector exact-small metric records
├── native.py      # opt-in raw-gate Pauli compiler and local split ledger
├── reference.py   # debug-only global direct-sum comparator
├── state.py       # frame-aware Clifford/coherent-operator router
└── README.md      # current claim boundary
```

Planned:

```text
instrument.py      # pulled measurement, reset, and Kraus branching
rounds.py          # persistent cross-round executor
memory.py          # classical controller and quantum-bath seams
record.py          # terminal raw-to-Record fold
evidence.py        # bond, truncation, contraction, runtime, and mass ledgers
```

The public prototype surface should remain small:

```python
state.apply_clifford(...)
state.apply_pauli_rotation(...)
branches = state.measure_reset(...)
state.advance_round()
```

## 6. Phase plan and acceptance gates

### Phase 0: baseline lock and isolated fork

Implemented:

- verify the source baseline is clean;
- record the exact upstream commit;
- create a no-hardlink working copy and independent branch;
- prevent accidental pushes to the upstream remote.

Gate:

- source baseline remains byte-for-byte Git-clean before and after work.

### Phase 1: persistent Quimb carrier

First slice implemented:

- defensive `CircuitPEPSSimpleUpdate` ownership;
- explicit qubit-to-site order;
- independent tensor, gauge-dictionary, gauge-array, and cache copies;
- coherent one-site rotations and Phase 3 multi-site tree routing;
- exact-small dense state export;
- exact local Z measure-reset branch with norm and configuration evidence;
- fail-closed NumPy complex128 state, operator, dense-audit, and gauge checks,
  including rejection of NumPy c64 coefficients and f32 angles;
- invalid, disconnected, or resource-exceeding routes fail atomically.

Remaining:

- explicit cluster-probability mode with approximation provenance;
- backend/device-safe gauge copies beyond the NumPy test path.

Gate:

- 1-, 2-, and 4-qubit amplitude or ray agreement with an independently
  written NumPy oracle at `cutoff=0` and sufficient bond;
- branch parent immutability and post-branch continued evolution;
- reversed site-order dense audits;
- a positive `1e-18` outcome remains a live branch;
- active tensor, gauge, and cache alias corruption cannot reach the parent;
- deliberate wrong normalization and shared-gauge corruptions must fail.

### Phase 2: Clifford frame and router

First slice implemented:

- backend-neutral signed `QubitPauliWord`;
- Stim left-composition frame;
- signed \(C^\dagger P C\) pullback;
- optional, distribution-version-gated SDIM 1.3.3 `dimension=2` bridge;
- Clifford-only route with zero PEPS calls;
- one coherent carrier call for a pulled Pauli rotation;
- event ledger with frame revision, PEPS gate count, and bond changes.

Remaining:

- cache an optional equation-ledger decomposition per frame revision;
- local Clifford refactor
  \((C,\phi)\mapsto(CQ^\dagger,Q\phi)\);
- generic \(4^k\) unitary expansion with an explicit resource guard.

Gate:

- noncommuting composition-direction fixtures;
- \(Y\)-phase and signed-Pauli fixtures;
- coherent-versus-twirled corruption;
- reverse target-order fixtures;
- bounded Stim/SDIM qubit frame differential in an isolated environment.

The isolated `gcapeps-sdim` environment now executes a bounded no-skip frame
differential: one frozen supported-gate sequence is compared after every
prefix, all signed Pauli pullbacks are compared at widths 1--3 after fixed
final frames, frame-copy isolation is checked, and three rejection cases are
atomic. Random circuits, end-to-end carrier-state differentials, and
generalized prime-\(d\) acceptance remain separate work.

### Phase 3: tree-routed coherent PEPO

Implemented exact-mechanics slice:

For the nonzero canonical rank-\(r\) coherent Pauli sum, record both its safe
union support and the smaller dependence set where local Pauli bodies differ.
Choose a deterministic connected routed tree \(T\) spanning that dependence
set. Common nonidentity factors are retained both at routing vertices and
outside the tree. The exact construction is

\[
D'_e\le
\begin{cases}
rD_e,& e\in T,\\
D_e,& e\notin T.
\end{cases}
\]

Implemented tasks:

1. absorb each signed-word phase once and combine duplicate bodies with stable
   real/imaginary summation, deleting only exact zeros;
2. record union support and find the local dependence set;
3. select a deterministic incremental shortest-path tree on the PEPS
   graph;
4. build equality-copy tensors on every routed vertex, including the root;
5. place coefficients only at the root and retain every common local body;
6. fuse only routed PEPO bonds into the raw gauged PEPS with
   \(g'_e=g_e\otimes\mathbf 1_r\);
7. freeze and validate pre/post dimensions on every graph edge;
8. preflight every local/total operator tensor, candidate tensor, predicted
   bond, PEPO-only Eq. (17) product, and combined PEPO/refactor product before
   block allocation;
9. keep the PEPO rank factor, refactor operator-Schmidt factor, their cumulative
   products, and the combined total in separate edge columns; the current
   no-refactor lowerer enforces the refactor factor as exactly one;
10. freeze a per-site/aggregate numerical-only resource ledger containing
    predicted/observed elements, logical complex128 bytes, dtype, and backend;
11. independently rederive route membership, bond growth, routed degree, local
    operator size, candidate tensor growth, and all three product ledgers from
    the frozen tree, while binding caller-owned limits, prior products, and
    pre-lowering gauge values to the exact routed and off-tree gauge rules;
12. at most 10 qubits, compare every production lowering on the current
    residual state with the complete phase- and scale-sensitive dense operator
    action before commit; use cancellation-stable backward scales and record
    above the ceiling that the state-action check was not run;
13. reject graph mismatch, nonfinite tensors/gauges, resource overflow,
    structural-zero operators, state-action corruption below the dense ceiling,
    and nonunitary operators that annihilate the state before commit;
14. keep Quimb's algebraic global direct sum only as a debug reference.

Current focused gate:

- 2x2 and 2x3 true-2D fixtures;
- horizontal, vertical, loop, and disconnected pulled support;
- dense state-action checks plus three exact-small full-basis
  reconstructions against an independently written test-side bitwise action;
- a two-qubit baseline for ordinary operator equality;
- a four-site fixture with a common nonidentity factor in `T \ W` and a
  degree-two coefficient-bearing root for reviewed repairs 1 and 2;
- a four-site single-root fixture with common nonidentity factors outside the
  tree for reviewed repairs 1 and 3;
- separate unfiltered-complete-collection gates for general clause witnesses
  and full-basis operator-level witnesses; focused or selector-filtered runs do
  not claim gate completeness;
- exact complex-amplitude agreement rather than fidelity-only agreement;
- the measured edge ledger satisfies equality with the uncompressed bound;
- construction-ledger predictions equal observed site and bond sizes;
- complex64 input and scalar widening, conversion downgrade, and every local,
  total, bond, and cumulative-rank resource overflow refuse atomically before
  local block allocation;
- deliberate route, bond-growth, PEPO-factor, refactor-factor, combined-
  product, degree, local-operator, and tensor-growth ledger corruptions, plus a
  same-size gauge-value corruption, are rejected;
- nontrivial existing gauges and continued native one/two-site evolution;
- a pairwise-distinct old gauge at bond dimension two locks the
  `(old_bond, term_label)` fusion convention against the reversed layout;
- a deliberate dense-correct global bond-growth corruption and a separate
  bond-correct amplitude corruption are both detected before commit.

This phase implements an untruncated construction and fixed-graph,
fixed-rank exact-small numerical checks; it does not prove generic operator
equivalence, efficient contraction, or small bond under repeated updates. The
product bound may still grow exponentially.

### Phase 3b: opt-in native Pauli rotations and forced truncation

Implemented engineering slice:

- keep `exact_tree` as the carrier default and expose
  `native_simple_update` only for Hermitian signed-Pauli rotations;
- re-root the deterministic routed tree at the last support site, then compile
  support-only basis changes, graph-edge raw complex128 SWAP/CNOT gates, one
  signed root `RZ`, reverse parity uncomputation, and inverse basis changes;
- restore dirty routing sites rather than treating them as clean workspaces;
- bind site order, full graph, route, every raw gate, canonical transcript, and
  SHA-256 plan digest; recompile and require exact plan equality before mutating
  an independently owned candidate, then commit only after every gauge, dtype,
  plan, and ledger validation succeeds;
- replay every native two-site gate on an uncapped shadow copied from the same
  candidate pre-state, then record full/kept local spectra, cap and cutoff keep
  counts, cause, dimension reduction, and positive discarded squared weight;
- keep the shadow and its factors outside the candidate and outside the exact
  PEPO/refactor Eq. (17) resource ledger.

Current construction gate:

- complete two-site basis-column equality against a literal `U_ZZ`;
- signed four-site routing through two asymmetric live router states;
- untruncated native/exact-tree state agreement;
- a preregistration-excluded pilot where `max_bond=1` removes a nonzero tail,
  plus high-cap, direct-final-gate, inert-cutoff, and cutoff-only controls;
- deliberate plan hash/order, cause/configuration/spectrum/count, dtype, and
  mutation corruptions fail closed.

The split ledger is a local simple-update diagnostic. Even when its spectrum is
a Schmidt spectrum on a bridge, it is not a generic loopy-PEPS, accumulated,
measurement, or Record error certificate. The held-out bridge experiment and
its independent dense anchor live in the parent repository and require clean,
commit-bound fork and parent identities before execution.

### Phase 4: hybrid instruments and cross-round state

Tasks:

- fork both outcomes from one immutable parent;
- apply pulled projectors as coherent PEPOs;
- compute raw conditional mass before normalization;
- normalize only positive children;
- apply reset in the correct physical/frame order;
- append absolute raw measurement columns;
- carry frame, PEPS, layout, mass, and memory into the next round;
- fold to Record only at the terminal frontier.

The round state machine is:

```text
round start
  -> ordered frame/residual operations
  -> measurement/reset forks
  -> append absolute raw columns
  -> retain surviving frame + PEPS + memory
  -> next round
terminal frontier
  -> total-mass and branch checks
  -> frozen XOR Record fold
```

For a frozen fold,

\[
r=Fm\oplus r_0,
\qquad
P_{\mathrm{Record}}(r)
=
\sum_{m:f(m)=r}P_{\mathrm{raw}}(m).
\]

The fold is terminal classical post-processing and cannot feed information
back into the quantum state.

Gate:

- complete two-round small-system branch enumeration;
- conditional and total mass conservation;
- structural-zero outcomes;
- reset reduced-state checks;
- raw/Record total variation against an independent oracle;
- wrong-reset, wrong-fold, sign, order, cache, and axis corruptions.

### Phase 5: finite-bond and contraction approximation

Keep state bond \(D\) separate from environment/contraction bond \(\chi\).
Record every cutoff, discarded weight, contraction plan, and raw branch mass.
Pair every approximate run with an exact-small or converged reference.

No local truncation loss alone certifies full state, measurement, or Record
fidelity.

### Phase 6: classical cross-round memory

Use a branch-local classical state

\[
m_{r+1}\sim K(m_{r+1}\mid m_r,h_r),
\qquad
\lambda_{r+1}=g(m_{r+1}),
\]

where \(\lambda_r\) controls later gates or channel parameters. Copy \(m_r\)
at every branch and include transition probability in path mass.

This supports record-dependent classical memory. It does not by itself prove
reduced-map backflow or quantum environmental memory.

### Phase 7: persistent quantum bath

Represent system and bath jointly:

\[
|\Psi_r\rangle
=
(C_{S,r}\otimes I_B)|\phi_{SB,r}\rangle .
\]

Bath sites persist across rounds and are never silently traced, reset, or
reinitialized. This phase requires a separate theory-first closure,
preregistration, process/instrument definition, and independent
system-plus-bath oracle before implementation or claims.

### Phase 8: matched plain-PEPS comparison

Plain PEPS and GCAPEPS must share:

- Quimb commit and numerical kernels;
- physical circuit, channel, measurement/reset schema, and graph;
- dtype, device, state-bond and environment-bond search spaces;
- tuning budget, timeout, OOM policy, and execution process;
- branch enumeration or sampling evidence class;
- accuracy gate and held-out candidate set.

The primary endpoint is matched-accuracy held-out runtime, not equal nominal
bond dimension. GCAPEPS timing includes tableau updates, pullback, routing,
branching, contractions, compression/refactor search, measurement/reset, and
Record aggregation.

Controls include Clifford-only, frame-disabled same-channel, coherent/null,
coherent/twirled, and deliberate sign/order/reset/fold/cache corruptions.

## 7. SDIM boundary

The current SDIM adapter:

- targets SDIM 1.3.3, inspected at
  `115c495b23ade35ef0f68b7299afef463129bf51`;
- fixes `dimension=2`;
- uses SDIM generators for frame updates;
- translates signed generators through Stim for a common qubit pullback
  interface;
- fails closed when the package or pinned version is unavailable.

The source inspection locator above constrains the adapter design; it does not
prove that the installed PyPI distribution bytes equal that Git commit. The
live environment currently verifies the installed distribution version, API
surface, and enumerated behavior, not a wheel-byte or source-commit identity.

Future prime-\(d\) work needs a generalized word with

\[
C^\dagger P C=\omega^k\widetilde P
\]

and a qudit residual/instrument implementation. Prime-\(d\) qutrit algebra is
not the same model as a computational qubit plus leakage level.

## 8. Current claim boundary

After the Phase 3 slice it is valid to say:

- an isolated Quimb fork exists;
- a persistent Quimb PEPS can serve as the residual carrier;
- Clifford updates can be routed without touching that PEPS;
- generic qubit coherent Pauli sums and high-weight/nonadjacent pulled Pauli
  rotations have an exact, untruncated tree route on the NumPy carrier path;
- the implementation records and checks every graph-edge bond dimension, and
  records per-site construction resources while keeping a global direct-sum
  comparator separate from production;
- the NumPy carrier is fail-closed at complex128 rather than silently casting;
- exact-small complete-vector comparisons have a strict, serializable
  amplitude/norm/fidelity metric record with no embedded pass verdict;
- exact-small local branch/reset and continued evolution are testable;
- an isolated, no-skip bounded Stim--SDIM 1.3.3 qubit frame differential is
  available for the enumerated prefixes, signed pullbacks, copy isolation,
  and rejection cases.

It is not valid to say:

- GCAPEPS is faster than plain PEPS or MPS;
- residual bond dimensions stay small;
- PEPS contraction is generally efficient;
- non-NumPy tree routing has live acceptance;
- finite-\(D\) truncation preserves state, measurement, or Record fidelity;
- the hybrid measurement/Record backend is complete;
- qutrit, leakage, prime-\(d\), or generalized-qudit SDIM acceptance is
  complete;
- non-Markovian QEC has been implemented or validated.

## 9. Project evidence used to define the boundary

The controlling evidence remains in the parent AI_QEC repository:

- `docs/SIMULATOR.md`
- `CONTEXT.md`
- `docs/FAITHFULNESS_PROTOCOL.md`
- `docs/NUMERICAL_PROVENANCE.md`
- `docs/simulator_validation/PEPS_PEPO_LITERATURE_LIBRARY_LANDSCAPE_2026-07-26.md`
- `docs/simulator_validation/PEPS_D5_COMPLETE_STATE_FIDELITY_RESULTS_2026-07-26.md`
- `docs/simulator_validation/GCAPEPS_MATHEMATICAL_FEASIBILITY_THEOREM_2026-07-27.md`
- `docs/simulator_validation/PEPS_XZZX_MEASUREMENT_RESET_RECORD_PREREG_V2_2026-07-27.md`
- `src/CAPEPS_EVIDENCE_BUNDLE_2026-07-27/`

The moved evidence anchor is parent commit
`fad86a9` (`Move CAPEPS evidence bundle under src`). Its root manifest covers
190 committed payload files; the 30 repository-ignored PDF text extractions
are explicitly local-only and excluded from that manifest.

Those sources support bounded representability and exact-small engineering
checks. They do not currently authorize an efficiency, complete Record,
qutrit/SDIM, or non-Markovian scientific result.
