"""PECP: the unified AI system integrating perpetual emergence and governance."""
from .cognition import CognitiveSnapshot, InternalReasoner
from .continuity import ContinuityMemoryKernel, ContinuousRunner
from .experiments import ExperimentResult, ParameterVector, pareto_frontier
from .faculties import CognitiveArchitecture, GovernanceMetacognition, ThoughtReasoning
from .advanced import ProofKernel, PolynomialNormalizer, FiniteConstraintSolver
from .governance import MissionContract, PolicyDecision, PolicyGate
from .knowledge import KnowledgeBase, KnowledgeItem
from .online_learning import IncrementalExperienceLearner
from .adapters import ObservationAdapter, ObservationAdapterRegistry
from .runtime import PECPRuntime
from .public_sources import FederatedPublicResearchAdapter, public_research_source_catalog
from .native_model import NativeCharacterLanguageModel, NativeModelDataset
from .native_neural import ByteBPETokenizer, NativeDecoderOnlyTransformer, NativeTransformerTrainer
from .corpus import NativeCorpusStream
from .evaluation import PCDEEvaluator, evaluate_runtime

__all__ = [
    "CognitiveSnapshot",
    "CognitiveArchitecture",
    "ProofKernel",
    "PolynomialNormalizer",
    "FiniteConstraintSolver",
    "GovernanceMetacognition",
    "ContinuityMemoryKernel",
    "ContinuousRunner",
    "ThoughtReasoning",
    "ExperimentResult",
    "InternalReasoner",
    "IncrementalExperienceLearner",
    "ObservationAdapter",
    "ObservationAdapterRegistry",
    "FederatedPublicResearchAdapter",
    "public_research_source_catalog",
    "NativeCharacterLanguageModel",
    "NativeModelDataset",
    "ByteBPETokenizer",
    "NativeDecoderOnlyTransformer",
    "NativeTransformerTrainer",
    "NativeCorpusStream",
    "PCDEEvaluator",
    "evaluate_runtime",
    "KnowledgeBase",
    "KnowledgeItem",
    "MissionContract",
    "ParameterVector",
    "PECPRuntime",
    "PolicyDecision",
    "PolicyGate",
    "pareto_frontier",
]
