"""PECP: governed, model-independent continuous adaptation protocol."""

from .cognition import (
    CalibrationReport,
    ConsciousnessIndicatorEvidence,
    ConsciousnessResearchMap,
    GlobalWorkspace,
    MetacognitiveForecast,
    MetacognitiveLedger,
    MetacognitiveOutcome,
    WorkspaceEntry,
    WorkspaceSelection,
)
from .core import (
    AgentConfig,
    EmergenceAgent,
    EmergenceLayer,
    GovernanceDecision,
    GovernanceKernel,
    MissionContract,
    PECPRuntime,
    Proposal,
    RunReport,
    TaskSpec,
)
from .governance import MissionContract as LegacyMissionContract
from .governance import PolicyDecision, PolicyGate
from .knowledge import KnowledgeBase, KnowledgeItem
from .metrics import (
    BenchmarkReport,
    ProposalObservation,
    TaskObservation,
    build_report,
    wilson_interval,
)
from .providers import (
    AnthropicMessagesProvider,
    GeminiGenerateContentProvider,
    GeminiInteractionsProvider,
    OpenAIResponsesProvider,
    ProviderError,
)
from .self_formation import (
    CapabilityEstimate,
    ObservationAttestor,
    DriveState,
    LearningGoal,
    SelfFormationEngine,
    SelfIdentity,
    SelfModel,
    SelfObservation,
)
from .store import SQLiteEventStore

__all__ = [
    "AgentConfig",
    "AnthropicMessagesProvider",
    "BenchmarkReport",
    "CapabilityEstimate",
    "CalibrationReport",
    "ConsciousnessIndicatorEvidence",
    "ConsciousnessResearchMap",
    "GlobalWorkspace",
    "MetacognitiveForecast",
    "MetacognitiveLedger",
    "MetacognitiveOutcome",
    "ObservationAttestor",
    "DriveState",
    "LearningGoal",
    "EmergenceAgent",
    "EmergenceLayer",
    "GeminiGenerateContentProvider",
    "GeminiInteractionsProvider",
    "GovernanceDecision",
    "GovernanceKernel",
    "KnowledgeBase",
    "KnowledgeItem",
    "LegacyMissionContract",
    "MissionContract",
    "OpenAIResponsesProvider",
    "PECPRuntime",
    "PolicyDecision",
    "PolicyGate",
    "Proposal",
    "ProposalObservation",
    "ProviderError",
    "RunReport",
    "SQLiteEventStore",
    "SelfFormationEngine",
    "SelfIdentity",
    "SelfModel",
    "SelfObservation",
    "TaskObservation",
    "TaskSpec",
    "WorkspaceEntry",
    "WorkspaceSelection",
    "build_report",
    "wilson_interval",
]
