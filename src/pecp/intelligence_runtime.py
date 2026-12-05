"""Unified facade that composes PECP cognitive systems into one persistent runtime."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from .autonomy import BoundedLearningOrchestrator, LearningTask, LearningTaskExecutor
from .causal_world import CausalObservation, CausalWorldModel
from .cognition import (
    GlobalWorkspace, MetacognitiveForecast, MetacognitiveOutcome, WorkspaceEntry,
)
from .consciousness_lab import (
    CSCTrial, CSCSubject, ConsciousnessLab, IntegratedSelfContinuitySubject, build_csc_trials,
)
from .continual_learning import (
    AdapterCheckpointStore, ContinualTask, LowRankContinualLearner,
)
from .cognitive_memory import (
    CognitiveMemoryStore, Episode, ProceduralSkill, ProspectiveIntention, SemanticFact,
)
from .embodiment import EmbodiedRuntime, GridWorld, GridWorldAdapter
from .social_cognition import BeliefHypothesis, SocialCognition, SocialObservation


class PECPIntelligenceRuntime:
    """Persistent cognitive services for the PECP governed-adaptation runtime.

    This facade does not replace P.A.E.M. or P.U.C.M. All semantic promotion,
    skill execution, prospective actions, and self-generated learning tasks
    require an explicit governance receipt.
    """

    def __init__(
        self,
        data_directory: str | Path,
        *,
        pecp_runtime: Any | None = None,
        database_name: str = "pecp-cognition.sqlite3",
    ) -> None:
        self.data_directory = Path(data_directory)
        self.data_directory.mkdir(parents=True, exist_ok=True)
        self.memory = CognitiveMemoryStore(self.data_directory / database_name)
        self.autonomy = BoundedLearningOrchestrator(self.data_directory / "learning-tasks.sqlite3")
        self.workspace = GlobalWorkspace()
        self.social = SocialCognition()
        self.consciousness_lab = ConsciousnessLab()
        self.pecp_runtime = pecp_runtime
        self.world_models: dict[str, CausalWorldModel] = {}
        self.learners: dict[str, LowRankContinualLearner] = {}
        self.embodied_episodes: dict[str, EmbodiedRuntime] = {}
        self._restore_social_state()

    def _restore_social_state(self) -> None:
        for agent_id in self.memory.social_agent_ids():
            record = self.memory.social_record(agent_id)
            for item in record["observations"]:
                self.social.observe(SocialObservation(
                    observation_id=item["observation_id"],
                    agent_id=item["agent_id"],
                    kind=item["kind"],
                    content=item["content"],
                    source_ref=item["source_ref"],
                    observed_at=item.get("observed_at"),
                    identity_authenticated=item.get("identity_authenticated",False),
                ))
            for item in record["inferred_beliefs"]:
                self.social.infer_belief(
                    hypothesis_id=item["hypothesis_id"],
                    agent_id=item["agent_id"],
                    proposition=item["proposition"],
                    supporting_observations=item["supporting_observations"],
                    contradicting_observations=item["contradicting_observations"],
                    alternatives=item.get("alternatives",()),
                    confidence=item["confidence"],
                )

    def attach_pecp_runtime(self, runtime: Any) -> None:
        if runtime is None or not hasattr(runtime, "get_self_model") or not hasattr(runtime, "get_self_learning_goals"):
            raise ValueError("runtime must expose the PECP self-model and learning-goal APIs")
        self.pecp_runtime = runtime
        runtime.cognitive_runtime = self

    def record_pecp_task_run(
        self, *, task_id: str, objective: str, run_id: str, report: Mapping[str, Any],
    ) -> None:
        if not all(isinstance(value,str) and value.strip() for value in (task_id,objective,run_id)):
            raise ValueError("task run identity fields are required")
        self.remember(Episode(
            episode_id=f"pecp-run:{run_id}",
            occurred_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            narrative=f"PECP completed governed task: {objective}",
            context={
                "task_id":task_id,
                "run_id":run_id,
                "generated":report.get("generated",0),
                "approved":report.get("approved",0),
                "rejected":report.get("rejected",0),
                "pending_review":report.get("pending_review",0),
                "failures":list(report.get("failures",[])),
            },
            outcome="processed",
            source_ref=f"run:{run_id}",
            confidence=1.0,
            trust="untrusted",
        ))

    async def propose_self_learning_tasks(
        self, *, budget_units: float = 10.0, timeout_seconds: float = 60.0,
        max_attempts: int = 1,
    ) -> list[dict[str,Any]]:
        if self.pecp_runtime is None:
            raise ValueError("attach a PECPRuntime before deriving self-learning tasks")
        model=await self.pecp_runtime.get_self_model()
        goals=await self.pecp_runtime.get_self_learning_goals(limit=20)
        proposed=[]
        for goal in goals:
            if goal.get("identity_id")!=model.identity.identity_id:
                continue
            task=self.propose_learning_goal(
                goal,budget_units=budget_units,timeout_seconds=timeout_seconds,
                max_attempts=max_attempts,task_id=f"self-learning:{goal['goal_id']}",
            )
            proposed.append({
                "task_id":task.task_id,
                "goal_id":task.goal_id,
                "status":"proposed",
                "requires_governance":True,
                "execution_authorized":False,
            })
        return proposed

    # Episodic and semantic memory -----------------------------------------
    def remember(self, episode: Episode) -> bool:
        return self.memory.add_episode(episode)

    def recall(self, query: str = "", *, limit: int = 20, include_untrusted: bool = True) -> list[dict[str,Any]]:
        return self.memory.search_episodes(query,limit=limit,include_untrusted=include_untrusted)

    def propose_fact(self, fact: SemanticFact) -> dict[str,Any]:
        if fact.status!="candidate":
            raise ValueError("new semantic facts must enter as candidates")
        return self.memory.add_semantic_fact(fact)

    def approve_fact(self,fact_id:str,*,governance_receipt:str)->None:
        self.memory.promote_semantic_fact(fact_id,authorization_ref=governance_receipt)

    def revoke_fact(self,fact_id:str,*,governance_receipt:str)->None:
        self.memory.revoke_semantic_fact(fact_id,authorization_ref=governance_receipt)

    def semantic_memory(self,subject:str="",predicate:str="",*,include_candidates:bool=False)->list[dict[str,Any]]:
        return self.memory.query_semantic_facts(subject,predicate,include_candidates=include_candidates)

    # Procedural and prospective memory -----------------------------------
    def propose_skill(self,skill:ProceduralSkill)->None:
        if skill.status!="candidate":
            raise ValueError("new skills must enter as candidates")
        self.memory.add_skill(skill)

    def induce_skill_from_experience(
        self, episode_ids: Sequence[str], *, skill_id: str, name: str,
        description: str, domain: str,
    ) -> ProceduralSkill:
        return self.memory.induce_skill_from_episodes(
            episode_ids,skill_id=skill_id,name=name,description=description,domain=domain
        )

    def approve_skill(self,skill_id:str,*,governance_receipt:str)->None:
        self.memory.authorize_skill(skill_id,authorization_ref=governance_receipt)

    def execute_skill(self,skill_id:str,context:Mapping[str,Any])->dict[str,Any]:
        return self.memory.execute_skill(skill_id,context)

    def remember_intention(self,intention:ProspectiveIntention)->None:
        self.memory.schedule_intention(intention)

    def approve_intention(self,intention_id:str,*,governance_receipt:str,decision_status:str="approved")->None:
        self.memory.authorize_intention(
            intention_id,decision_status=decision_status,authorization_ref=governance_receipt
        )

    def due_intentions(self,*,now:str|None=None,limit:int=20)->list[dict[str,Any]]:
        return self.memory.due_intentions(now=now,limit=limit)

    def complete_intention(self,intention_id:str,*,completion_ref:str)->None:
        self.memory.complete_intention(intention_id,completion_ref=completion_ref)

    # Metacognition --------------------------------------------------------
    def record_forecast(self,forecast:MetacognitiveForecast)->None:
        self.memory.record_metacognitive_forecast(asdict(forecast))

    def record_forecast_outcome(self,outcome:MetacognitiveOutcome)->None:
        self.memory.record_metacognitive_outcome(asdict(outcome))

    def metacognitive_report(self,*,bins:int=10,domain:str="")->dict[str,Any]:
        return self.memory.metacognitive_calibration_report(bins=bins,domain=domain)

    # Social cognition -----------------------------------------------------
    def observe_agent(self,observation:SocialObservation)->None:
        self.social.observe(observation)
        self.memory.record_social_observation(asdict(observation))

    def infer_agent_belief(
        self,*,hypothesis_id:str,agent_id:str,proposition:str,
        supporting_observations:Sequence[str],contradicting_observations:Sequence[str]=(),
        alternatives:Sequence[str]=(),confidence:float,
    )->BeliefHypothesis:
        belief=self.social.infer_belief(
            hypothesis_id=hypothesis_id,agent_id=agent_id,proposition=proposition,
            supporting_observations=supporting_observations,
            contradicting_observations=contradicting_observations,
            alternatives=alternatives,confidence=confidence,
        )
        self.memory.record_social_belief(asdict(belief))
        return belief

    def social_model(self,agent_id:str)->dict[str,Any]:
        return self.social.model(agent_id)

    # Causal and predictive world model -----------------------------------
    def register_world_model(
        self,model_id:str,parent_graph:Mapping[str,Sequence[str]],*,minimum_interventions_per_parent:int=3
    )->CausalWorldModel:
        if not isinstance(model_id,str) or not model_id.strip():
            raise ValueError("model_id is required")
        if model_id in self.world_models:
            raise ValueError("world model already registered in this runtime")
        model=CausalWorldModel(
            parent_graph,minimum_interventions_per_parent=minimum_interventions_per_parent
        )
        for raw in self.memory.causal_observations(model_id):
            model.add_observation(CausalObservation(
                observation_id=raw["observation_id"],values=raw["values"],
                interventions=raw.get("interventions",{}),source_ref=raw["source_ref"],
                environment_id=raw["environment_id"],randomized=raw.get("randomized",False),
            ))
        self.world_models[model_id]=model
        return model

    def observe_world(self,model_id:str,observation:CausalObservation)->None:
        model=self.world_models[model_id]
        model.add_observation(observation)
        self.memory.record_causal_observation(model_id,{
            "observation_id":observation.observation_id,
            "values":dict(observation.values),"interventions":dict(observation.interventions),
            "source_ref":observation.source_ref,"environment_id":observation.environment_id,
            "randomized":observation.randomized,
        })

    def fit_world_model(self,model_id:str,*,targets:Sequence[str]|None=None)->dict[str,Any]:
        return {
            name:eq.to_dict()
            for name,eq in self.world_models[model_id].fit(targets=targets).items()
        }

    def predict_world(self,model_id:str,inputs:Mapping[str,float],*,interventions:Mapping[str,float]|None=None)->dict[str,float]:
        return self.world_models[model_id].predict(inputs,interventions=interventions)

    def counterfactual_world(
        self,model_id:str,inputs:Mapping[str,float],*,cause:str,value:float,target:str
    )->dict[str,Any]:
        return asdict(self.world_models[model_id].counterfactual(
            inputs,cause=cause,value=value,target=target
        ))

    def save_world_model(self,model_id:str)->str:
        path=self.data_directory/f"world-model-{model_id}.json"
        self.world_models[model_id].save(path)
        return str(path)

    # Embodiment -----------------------------------------------------------
    def create_simulated_body(
        self,body_id:str,*,width:int=6,height:int=6,start:tuple[int,int]=(0,0),
        goal:tuple[int,int]=(5,5),obstacles:Sequence[tuple[int,int]]=(),max_steps:int=64,
    )->EmbodiedRuntime:
        if not body_id.strip() or body_id in self.embodied_episodes:
            raise ValueError("body_id must be non-empty and unique")
        world=GridWorld(width=width,height=height,start=start,goal=goal,obstacles=obstacles)
        adapter=GridWorldAdapter(world)
        runtime=EmbodiedRuntime(adapter,adapter,max_steps_per_episode=max_steps)
        self.embodied_episodes[body_id]=runtime
        return runtime

    def run_embodied_episode(self,body_id:str,*,episode_id:str|None=None)->dict[str,Any]:
        runtime=self.embodied_episodes[body_id]
        report=runtime.run_navigation_episode()
        eid=episode_id or str(uuid4())
        self.remember(Episode(
            episode_id=eid,occurred_at=report.get("final_observation",{}).get("observed_at","simulated"),
            narrative=f"Embodied simulation navigation episode for {body_id}",
            context={"body_id":body_id,"trace":report.get("trace",[]),"simulated":True},
            outcome="goal_reached" if report["success"] else report.get("reason","failed"),
            source_ref="simulation:gridworld",confidence=1.0,trust="untrusted",
        ))
        return report

    # Continual parameter-efficient learning -------------------------------
    def create_continual_learner(
        self,learner_id:str,*,base_weights:Sequence[Sequence[float]],rank:int=2,
        learning_rate:float=0.01,seed:int=7,
    )->LowRankContinualLearner:
        if not learner_id.strip() or learner_id in self.learners:
            raise ValueError("learner_id must be non-empty and unique")
        checkpoints=AdapterCheckpointStore(self.data_directory/f"adapter-{learner_id}.sqlite3")
        learner=LowRankContinualLearner(
            base_weights=base_weights,rank=rank,learning_rate=learning_rate,
            seed=seed,checkpoint_store=checkpoints,
        )
        self.learners[learner_id]=learner
        return learner

    def train_model_task(self,learner_id:str,task:ContinualTask,**kwargs:Any)->dict[str,Any]:
        report=self.learners[learner_id].train_task(task,**kwargs)
        self.remember(Episode(
            episode_id=f"adapter-training:{learner_id}:{task.task_id}",
            occurred_at="adapter-update",
            narrative=f"Low-rank continual-learning update for {task.task_id}",
            context=report.to_dict(),outcome="accepted" if report.accepted else "rolled_back",
            source_ref=f"adapter-checkpoint:{learner_id}:{report.adapter_version_after}",
            confidence=1.0,trust="untrusted",
        ))
        return report.to_dict()

    # Autonomous learning task control ------------------------------------
    def propose_learning_goal(self,goal:Mapping[str,Any],*,budget_units:float=10.0,
                               timeout_seconds:float=60.0,max_attempts:int=1,
                               task_id:str|None=None)->LearningTask:
        required=("goal_id","domain","objective")
        if not isinstance(goal,Mapping) or any(not isinstance(goal.get(k),str) or not goal[k].strip() for k in required):
            raise ValueError("self-generated learning goal is invalid")
        task=LearningTask(
            task_id=task_id or str(uuid4()),goal_id=goal["goal_id"],domain=goal["domain"],
            objective=goal["objective"],payload={"source_generation":goal.get("source_generation"),
            "rationale":goal.get("rationale",""),"source_observation_ids":goal.get("source_observation_ids",[])},
            max_attempts=max_attempts,budget_units=budget_units,timeout_seconds=timeout_seconds,
        )
        self.autonomy.propose(task)
        return task

    def authorize_learning_goal(self,task_id:str,*,decision_status:str,governance_receipt:str)->None:
        self.autonomy.authorize(task_id,decision_status=decision_status,authorization_ref=governance_receipt)

    async def execute_one_learning_goal(self,executor:LearningTaskExecutor)->dict[str,Any]|None:
        return await self.autonomy.run_next(executor)

    async def inspect_base_self_model(self)->dict[str,Any]|None:
        if self.pecp_runtime is None:
            return None
        model=await self.pecp_runtime.get_self_model()
        goals=await self.pecp_runtime.get_self_learning_goals(limit=20)
        return {"self_model":model.to_dict(),"learning_goals":goals}

    # Consciousness research ------------------------------------------------
    def run_csc_experiment(
        self,*,subject:CSCSubject|None=None,trials:Sequence[CSCTrial]|None=None,
        experiment_id:str|None=None,seed:int=41,
    )->dict[str,Any]:
        experiment=experiment_id or str(uuid4())
        report=self.consciousness_lab.run(
            subject or IntegratedSelfContinuitySubject(),
            tuple(trials or build_csc_trials()),
            seed=seed,
            preregistered=True,
        )
        self.memory.record_consciousness_experiment(report,experiment_id=experiment)
        return report

    def research_reports(self,*,hypothesis_id:str="",limit:int=50)->list[dict[str,Any]]:
        return self.memory.consciousness_experiments(hypothesis_id,limit=limit)

    def status(self)->dict[str,Any]:
        return {
            "memory_classes":["episodic","semantic","procedural","prospective"],
            "metacognitive_ledger":"persistent",
            "global_workspace":"bounded_and_provenance_labeled",
            "social_cognition":"persistent_observations_and_inferences",
            "causal_world_models":sorted(self.world_models),
            "embodied_simulations":sorted(self.embodied_episodes),
            "continual_learners":sorted(self.learners),
            "autonomous_learning_queue":"durable_and_governance_gated",
            "consciousness_research_hypothesis":"Counterfactual Self-Continuity",
            "consciousness_verdict":"undetermined",
            "physical_actuation":"disabled",
            "mission_authority":"P.U.C.M. remains external to self-generated goals and memory",
        }
