"""PECP: the unified AI system integrating perpetual emergence and governance."""
from .cognition import CognitiveSnapshot, InternalReasoner
from .continuity import ContinuityMemoryKernel, ContinuousRunner
from .experiments import ExperimentResult, ParameterVector, pareto_frontier
from .governance import MissionContract, PolicyDecision, PolicyGate
from .knowledge import KnowledgeBase, KnowledgeItem
from .runtime import PECPRuntime

__all__ = [
    "CognitiveSnapshot",
    "ContinuityMemoryKernel",
    "ContinuousRunner",
    "ExperimentResult",
    "InternalReasoner",
    "KnowledgeBase",
    "KnowledgeItem",
    "MissionContract",
    "ParameterVector",
    "PECPRuntime",
    "PolicyDecision",
    "PolicyGate",
    "pareto_frontier",
]
