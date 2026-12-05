"""PECP: governed, model-independent continuous adaptation protocol."""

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
from .store import SQLiteEventStore

__all__ = [
    "AgentConfig",
    "AnthropicMessagesProvider",
    "BenchmarkReport",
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
    "TaskObservation",
    "TaskSpec",
    "build_report",
    "wilson_interval",
]
