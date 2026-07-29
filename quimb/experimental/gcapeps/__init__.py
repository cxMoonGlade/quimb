"""Experimental Clifford-augmented Quimb PEPS carrier.

The API is intentionally opt-in and may change while hybrid measurement,
Record folding, finite-bond evidence, and non-NumPy backends are developed.
"""

from ._numerics import NUMERICAL_TOLERANCE
from .carrier import (
    DENSE_OPERATOR_ACTION_MAX_QUBITS,
    BranchEvidence,
    CarrierStateError,
    DenseOperatorActionEvidence,
    MeasurementBranch,
    QuimbPEPSCarrier,
    ResidualUpdate,
    UnsupportedResidualOperation,
)
from .coherent import (
    CoherentPauliSum,
    CoherentPauliTerm,
    StructuralZeroOperator,
)
from .compression import (
    TreeCompressionExecutionResult,
    TreeCompressionGaugeRecord,
    TreeCompressionLedger,
    TreeCompressionSplitRecord,
    execute_tree_identity_compression,
    validate_tree_compression_circuit,
)
from .frame import (
    SDIM_INSPECTED_COMMIT,
    SDIM_SUPPORTED_VERSION,
    CliffordFrame,
    FrameBackendStatus,
    FrameBackendUnavailable,
    SdimCliffordFrame,
    StimCliffordFrame,
    sdim_backend_status,
)
from .metrics import ExactStateMetrics, evaluate_exact_state_metrics
from .native import (
    NativeExecutionResult,
    NativeGateStep,
    NativePauliRotationPlan,
    NativeSplitRecord,
    NativeTruncationLedger,
    compile_native_pauli_rotation,
    execute_native_pauli_rotation,
)
from .ownership import OwnershipEventMetadata
from .pauli import (
    PAULI_MATRICES,
    QubitPauliWord,
    local_pauli_matrix,
    local_pauli_rotation_matrix,
)
from .pepo import (
    DEFAULT_MAX_LOCAL_OPERATOR_ELEMENTS,
    EdgeBondUpdate,
    TreePEPOLowering,
)
from .reference import (
    GlobalDirectSumReference,
    build_global_direct_sum_reference,
)
from .resources import (
    COMPLEX128_BYTES_PER_ELEMENT,
    GCAPEPSResourceLimits,
    PEPOConstructionLedger,
    PEPOResourceError,
    SiteTensorUpdate,
)
from .routing import (
    RoutedTree,
    RoutingError,
    deterministic_routing_tree,
)
from .state import (
    GCAPEPSState,
    PauliRotationCarrier,
    RoutingEvent,
)

__all__ = (
    "NUMERICAL_TOLERANCE",
    "PAULI_MATRICES",
    "SDIM_INSPECTED_COMMIT",
    "SDIM_SUPPORTED_VERSION",
    "BranchEvidence",
    "CarrierStateError",
    "CliffordFrame",
    "COMPLEX128_BYTES_PER_ELEMENT",
    "DENSE_OPERATOR_ACTION_MAX_QUBITS",
    "DenseOperatorActionEvidence",
    "CoherentPauliSum",
    "CoherentPauliTerm",
    "DEFAULT_MAX_LOCAL_OPERATOR_ELEMENTS",
    "EdgeBondUpdate",
    "ExactStateMetrics",
    "FrameBackendStatus",
    "FrameBackendUnavailable",
    "GCAPEPSResourceLimits",
    "GCAPEPSState",
    "GlobalDirectSumReference",
    "MeasurementBranch",
    "NativeExecutionResult",
    "NativeGateStep",
    "NativePauliRotationPlan",
    "NativeSplitRecord",
    "NativeTruncationLedger",
    "OwnershipEventMetadata",
    "PEPOConstructionLedger",
    "PEPOResourceError",
    "PauliRotationCarrier",
    "QubitPauliWord",
    "QuimbPEPSCarrier",
    "ResidualUpdate",
    "RoutingEvent",
    "RoutedTree",
    "RoutingError",
    "SdimCliffordFrame",
    "StimCliffordFrame",
    "StructuralZeroOperator",
    "SiteTensorUpdate",
    "TreeCompressionExecutionResult",
    "TreeCompressionGaugeRecord",
    "TreeCompressionLedger",
    "TreeCompressionSplitRecord",
    "TreePEPOLowering",
    "UnsupportedResidualOperation",
    "build_global_direct_sum_reference",
    "compile_native_pauli_rotation",
    "execute_native_pauli_rotation",
    "execute_tree_identity_compression",
    "validate_tree_compression_circuit",
    "local_pauli_matrix",
    "local_pauli_rotation_matrix",
    "deterministic_routing_tree",
    "evaluate_exact_state_metrics",
    "sdim_backend_status",
)
