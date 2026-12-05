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
    "GovernanceDecision",
    "GovernanceKernel",
    "MissionContract",
    "OpenAIResponsesProvider",
    "PECPRuntime",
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
