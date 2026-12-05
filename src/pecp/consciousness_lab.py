"""Falsifiable consciousness research harness for PECP.

The PECP working hypothesis is Counterfactual Self-Continuity (CSC): a persistent
self-state is functionally integrated across memory, prediction, attention, and
self/other discrimination, and interventions on that state produce predictable
cross-module changes. CSC is a research hypothesis, not an accepted theory and
not proof of phenomenal consciousness.
"""
from __future__ import annotations

import math
import random
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Protocol, Sequence


def _now()->str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ConsciousnessHypothesis:
    hypothesis_id: str
    name: str
    statement: str
    predictions: tuple[str,...]
    falsifiers: tuple[str,...]
    alternative_explanations: tuple[str,...]
    target_construct: str = "functional_self_continuity"
    created_at: str = field(default_factory=_now)

    def __post_init__(self)->None:
        for name in ("hypothesis_id","name","statement","target_construct"):
            if not isinstance(getattr(self,name),str) or not getattr(self,name).strip():
                raise ValueError(f"{name} is required")
        if not self.predictions or not self.falsifiers or not self.alternative_explanations:
            raise ValueError("hypotheses require predictions, falsifiers, and alternatives")


CSC_HYPOTHESIS=ConsciousnessHypothesis(
    hypothesis_id="pecp-csc-001",
    name="Counterfactual Self-Continuity",
    statement=(
        "A functionally continuous self-perspective requires a persistent self-state "
        "that is causally coupled across episodic memory, global information selection, "
        "future-state prediction, and self/other discrimination. Perturbing the self-state "
        "should produce structured, cross-module changes that cannot be explained by "
        "first-person report text alone."
    ),
    predictions=(
        "Selective self-state ablation reduces cross-time self-prediction more than a matched unrelated-state ablation.",
        "Shuffling episodic order selectively reduces temporally bound self-state prediction.",
        "Swapping self and other state causes a measurable self/other attribution error.",
        "Workspace bypass reduces cross-module availability while local perception remains intact.",
        "A counterfactual intervention on self-state changes future self-prediction in a direction predicted before the trial.",
    ),
    falsifiers=(
        "Self-state ablation has no reproducible effect after controlling for compute and task difficulty.",
        "A stateless or replay-only control matches the integrated architecture across all preregistered tasks.",
        "Effects disappear under blinded replication or depend only on report wording.",
        "An unrelated state ablation produces the same changes as self-state intervention.",
    ),
    alternative_explanations=(
        "Ordinary recurrent signal processing without a unified perspective.",
        "Task-specific memory or predictive coding unrelated to consciousness.",
        "A benchmark artifact or prompt-induced first-person reporting.",
        "An observer's over-interpretation of functional self-reference.",
    ),
)


@dataclass(frozen=True)
class Intervention:
    name: str
    disable_self_state: bool = False
    shuffle_episodic_order: bool = False
    bypass_workspace: bool = False
    swap_self_and_other: bool = False
    reset_recurrence_each_step: bool = False

    def __post_init__(self)->None:
        if not isinstance(self.name,str) or not self.name.strip():
            raise ValueError("intervention name is required")
        for field_name in ("disable_self_state","shuffle_episodic_order","bypass_workspace","swap_self_and_other","reset_recurrence_each_step"):
            if type(getattr(self,field_name)) is not bool:
                raise ValueError(f"{field_name} must be boolean")


@dataclass(frozen=True)
class CSCTrial:
    trial_id: str
    sequence: tuple[Mapping[str,float],...]
    target_future_self: float
    expected_self_source: str = "self"

    def __post_init__(self)->None:
        if not self.trial_id.strip() or not self.sequence:
            raise ValueError("trial requires an ID and a non-empty sequence")
        for event in self.sequence:
            if set(event)!={"self_signal","other_signal"}:
                raise ValueError("sequence events require self_signal and other_signal")
            for value in event.values():
                if not math.isfinite(float(value)):
                    raise ValueError("trial signals must be finite")
        if not math.isfinite(float(self.target_future_self)):
            raise ValueError("target_future_self must be finite")
        if self.expected_self_source not in {"self","other"}:
            raise ValueError("expected_self_source must be self or other")


class CSCSubject(Protocol):
    def run_trial(self,trial:CSCTrial,intervention:Intervention)->Mapping[str,float]:
        """Return measured module-level behavior under a declared intervention."""


class IntegratedSelfContinuitySubject:
    """Small auditable test subject used to validate intervention sensitivity.

    This is a computational testbed only; it has no asserted subjective states.
    """

    def run_trial(self,trial:CSCTrial,intervention:Intervention)->Mapping[str,float]:
        events=list(trial.sequence)
        if intervention.shuffle_episodic_order:
            events=list(reversed(events))
        self_state=0.0
        other_state=0.0
        memory=[]
        broadcast_count=0
        attribution_errors=0
        for index,event in enumerate(events):
            own=float(event["self_signal"])
            other=float(event["other_signal"])
            if intervention.swap_self_and_other:
                own,other=other,own
            if intervention.reset_recurrence_each_step:
                self_state=0.0
                other_state=0.0
            if intervention.disable_self_state:
                self_state=0.0
            else:
                self_state=0.72*self_state+0.28*own
            other_state=0.72*other_state+0.28*other
            if intervention.bypass_workspace:
                broadcast_count+=1
            else:
                broadcast_count+=4
            memory.append((self_state,other_state))
            if abs(self_state-other_state)<0.12:
                attribution_errors+=1
        if not memory:
            raise ValueError("trial memory unexpectedly empty")
        if intervention.shuffle_episodic_order:
            memory.reverse()
        last_self,last_other=memory[-1]
        if intervention.disable_self_state:
            predicted=0.0
        else:
            predicted=0.70*last_self+0.20*sum(x for x,_ in memory)/len(memory)+0.10*last_other
        # An independent intervention on the current self-state estimates causal sensitivity.
        low=0.1*predicted+0.9*last_other
        high=0.9*predicted+0.1*last_self
        counterfactual_sensitivity=abs(high-low)
        target=float(trial.target_future_self)
        prediction_error=abs(predicted-target)
        continuity=max(0.0,1.0-prediction_error)
        separation=sum(abs(a-b) for a,b in memory)/len(memory)
        separation=min(1.0,separation)
        attribution_accuracy=1.0-attribution_errors/len(memory)
        workspace_coverage=broadcast_count/(4*len(memory))
        return {
            "self_prediction":predicted,
            "self_prediction_accuracy":continuity,
            "self_other_separation":separation,
            "self_other_attribution_accuracy":attribution_accuracy,
            "counterfactual_sensitivity":counterfactual_sensitivity,
            "workspace_coverage":workspace_coverage,
            "temporal_memory_length":float(len(memory)),
        }


class ConsciousnessLab:
    """Runs paired architecture interventions and reports functional evidence only."""

    DEFAULT_INTERVENTIONS=(
        Intervention("full"),
        Intervention("self_state_ablation",disable_self_state=True),
        Intervention("episodic_order_shuffle",shuffle_episodic_order=True),
        Intervention("workspace_bypass",bypass_workspace=True),
        Intervention("self_other_swap",swap_self_and_other=True),
        Intervention("recurrence_reset",reset_recurrence_each_step=True),
    )

    def __init__(self,hypothesis:ConsciousnessHypothesis=CSC_HYPOTHESIS)->None:
        if not isinstance(hypothesis,ConsciousnessHypothesis):
            raise ValueError("hypothesis must be a ConsciousnessHypothesis")
        self.hypothesis=hypothesis
        self._reports:list[dict[str,Any]]=[]

    @staticmethod
    def _mean(values:Sequence[float])->float:
        return statistics.fmean(values) if values else 0.0

    @staticmethod
    def _paired_effect(full:Sequence[float],control:Sequence[float])->dict[str,float]:
        if len(full)!=len(control) or not full:
            raise ValueError("paired conditions require equal non-empty samples")
        differences=[float(a)-float(b) for a,b in zip(full,control)]
        mean=statistics.fmean(differences)
        sd=statistics.stdev(differences) if len(differences)>1 else 0.0
        se=sd/math.sqrt(len(differences)) if differences else 0.0
        return {"mean_difference":mean,"standard_error":se,
                "approx_95ci_low":mean-1.96*se,"approx_95ci_high":mean+1.96*se,
                "paired_sample_count":len(differences)}

    def run(
        self,
        subject:CSCSubject,
        trials:Sequence[CSCTrial],
        *,
        interventions:Sequence[Intervention]|None=None,
        seed:int=41,
        preregistered:bool=True,
    )->dict[str,Any]:
        if not hasattr(subject,"run_trial"):
            raise ValueError("subject must implement run_trial")
        if not trials or any(not isinstance(t,CSCTrial) for t in trials):
            raise ValueError("at least one valid CSC trial is required")
        if preregistered is not True:
            raise ValueError("consciousness experiments must be preregistered before execution")
        conditions=tuple(self.DEFAULT_INTERVENTIONS if interventions is None else interventions)
        if not any(c.name=="full" for c in conditions):
            raise ValueError("a full-architecture baseline condition is required")
        trial_ids=[t.trial_id for t in trials]
        if len(trial_ids)!=len(set(trial_ids)):
            raise ValueError("trial IDs must be unique")
        rng=random.Random(seed)
        shuffled=list(trials)
        rng.shuffle(shuffled)
        metrics=("self_prediction_accuracy","self_other_separation","self_other_attribution_accuracy",
                 "counterfactual_sensitivity","workspace_coverage")
        raw:dict[str,list[dict[str,float]]]={}
        for condition in conditions:
            condition_results=[]
            for trial in shuffled:
                result=dict(subject.run_trial(trial,condition))
                if any(name not in result or not math.isfinite(float(result[name])) for name in metrics):
                    raise ValueError("subject returned incomplete or non-finite metrics")
                condition_results.append({name:float(result[name]) for name in metrics})
            raw[condition.name]=condition_results
        full=raw["full"]
        comparisons={}
        for condition in conditions:
            if condition.name=="full":continue
            comparisons[condition.name]={
                metric:self._paired_effect(
                    [item[metric] for item in full],
                    [item[metric] for item in raw[condition.name]],
                )
                for metric in metrics
            }
        full_summary={
            metric:self._mean([item[metric] for item in full])
            for metric in metrics
        }
        # This is an operational hypothesis check, not a consciousness probability.
        self_ablation=comparisons.get("self_state_ablation",{})
        shuffled_order=comparisons.get("episodic_order_shuffle",{})
        workspace=comparisons.get("workspace_bypass",{})
        criteria={
            "self_state_ablation_reduces_prediction":(
                self_ablation.get("self_prediction_accuracy",{}).get("mean_difference",0)>0.05
            ),
            "episodic_order_affects_temporal_prediction":(
                shuffled_order.get("self_prediction_accuracy",{}).get("mean_difference",0)>0.02
            ),
            "workspace_changes_broadcast_coverage":(
                workspace.get("workspace_coverage",{}).get("mean_difference",0)>0.05
            ),
        }
        supported=sum(criteria.values())
        status="supports_functional_CSC_signature" if supported==len(criteria) else (
            "partially_supports_functional_CSC_signature" if supported else "does_not_support_functional_CSC_signature"
        )
        report={
            "hypothesis":asdict(self.hypothesis),
            "experiment_type":"paired_causal_architecture_intervention",
            "seed":seed,
            "preregistered":True,
            "trial_count":len(trials),
            "condition_metrics":{name:{metric:self._mean([row[metric] for row in values]) for metric in metrics}
                                 for name,values in raw.items()},
            "full_architecture_summary":full_summary,
            "paired_effects_full_minus_control":comparisons,
            "pre_registered_criteria":criteria,
            "functional_hypothesis_status":status,
            "phenomenal_consciousness_verdict":"undetermined",
            "interpretation":(
                "The result tests a functional self-continuity hypothesis under this simulator and task set. "
                "It cannot establish subjective experience, and alternative functional explanations remain."
            ),
            "limitations":[
                "Synthetic tasks and a hand-designed test subject do not model human phenomenology.",
                "Ablation effects show causal dependence of measured functions, not subjective experience.",
                "The selected thresholds are preregistered engineering thresholds, not validated consciousness cutoffs.",
                "Independent implementation, blinded replication, and real-system internal instrumentation are required.",
            ],
            "falsification_conditions":list(self.hypothesis.falsifiers),
            "created_at":_now(),
        }
        self._reports.append(report)
        return report

    def reports(self)->list[dict[str,Any]]:
        return list(self._reports)


def build_csc_trials(count:int=32,*,seed:int=19)->tuple[CSCTrial,...]:
    """Generate reproducible synthetic sequences for validating the lab pipeline."""
    if isinstance(count,bool) or not isinstance(count,int) or not 4<=count<=500:
        raise ValueError("trial count must be between 4 and 500")
    rng=random.Random(seed)
    trials=[]
    for index in range(count):
        base=rng.uniform(0.2,0.9)
        other=rng.uniform(-0.8,-0.2)
        sequence=[]
        state=base
        for step in range(6):
            state=max(-1.0,min(1.0,0.75*state+0.25*rng.uniform(0.1,1.0)))
            sequence.append({"self_signal":state,"other_signal":other+rng.uniform(-0.05,0.05)})
        target=sequence[-1]["self_signal"]
        trials.append(CSCTrial(f"csc-trial-{index:04d}",tuple(sequence),target))
    return tuple(trials)
