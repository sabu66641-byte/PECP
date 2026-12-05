"""Grounded sensor/action interfaces with a deterministic safe simulator.

Physical actuation is disabled by default. The included environment is a
non-harmful grid-world used to verify perception -> planning -> action -> feedback.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Protocol, Sequence


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class SensorFrame:
    frame_id: str
    sensor_id: str
    observed_at: str
    values: Mapping[str, Any]
    source_ref: str
    simulated: bool = True

    def __post_init__(self) -> None:
        for name in ("frame_id","sensor_id","observed_at","source_ref"):
            if not isinstance(getattr(self,name),str) or not getattr(self,name).strip():
                raise ValueError(f"{name} is required")
        if not isinstance(self.values,Mapping):
            raise ValueError("sensor values must be a mapping")
        if type(self.simulated) is not bool:
            raise ValueError("simulated must be a boolean")


class SensorAdapter(Protocol):
    def read(self) -> SensorFrame: ...


class ActionAdapter(Protocol):
    def act(self, action: str, *, authorization_ref: str) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class EmbodiedStep:
    observation: SensorFrame
    action: str
    result: Mapping[str, Any]
    step_number: int


class GridWorld:
    """A deterministic, non-violent 2-D navigation simulation."""

    ACTIONS = {
        "north": (0,-1), "south": (0,1), "east": (1,0), "west": (-1,0),
        "wait": (0,0),
    }

    def __init__(
        self,
        *,
        width: int = 6,
        height: int = 6,
        start: tuple[int,int] = (0,0),
        goal: tuple[int,int] = (5,5),
        obstacles: Sequence[tuple[int,int]] = (),
    ) -> None:
        if any(isinstance(x,bool) or not isinstance(x,int) or x<2 or x>64 for x in (width,height)):
            raise ValueError("world dimensions must be integers from 2 to 64")
        self.width,self.height=width,height
        self.position=start
        self.goal=goal
        self.obstacles=frozenset(obstacles)
        self.steps=0
        self._validate_position(start,"start")
        self._validate_position(goal,"goal")
        for cell in self.obstacles:
            self._validate_position(cell,"obstacle")
        if start in self.obstacles or goal in self.obstacles:
            raise ValueError("start and goal cannot be obstacles")

    def _validate_position(self, position: tuple[int,int], label: str) -> None:
        if not isinstance(position,tuple) or len(position)!=2 or any(isinstance(x,bool) or not isinstance(x,int) for x in position):
            raise ValueError(f"{label} must be an integer coordinate pair")
        if not 0<=position[0]<self.width or not 0<=position[1]<self.height:
            raise ValueError(f"{label} is outside the world")

    def observe(self) -> SensorFrame:
        x,y=self.position
        local={
            name:(
                not (0 <= x+dx < self.width and 0 <= y+dy < self.height)
                or (x+dx,y+dy) in self.obstacles
            )
            for name,(dx,dy) in self.ACTIONS.items() if name!="wait"
        }
        return SensorFrame(
            frame_id=f"grid-frame-{self.steps}",
            sensor_id="gridworld.position-and-proximity",
            observed_at=_now(),
            values={
                "position":[x,y],
                "goal":[self.goal[0],self.goal[1]],
                "nearby_obstacles":local,
                "goal_reached":self.position==self.goal,
                "step_count":self.steps,
                "world_size":[self.width,self.height],
            },
            source_ref=f"simulation:gridworld:{self.width}x{self.height}",
            simulated=True,
        )

    def act(self, action: str, *, authorization_ref: str = "simulation-policy") -> Mapping[str,Any]:
        if not authorization_ref.strip():
            raise ValueError("action requires an authorization reference")
        if action not in self.ACTIONS:
            raise ValueError("unsupported simulated action")
        dx,dy=self.ACTIONS[action]
        candidate=(self.position[0]+dx,self.position[1]+dy)
        accepted=True
        reason="moved"
        if action=="wait":
            reason="waited"
        elif not (0<=candidate[0]<self.width and 0<=candidate[1]<self.height):
            accepted=False; reason="world_boundary"
        elif candidate in self.obstacles:
            accepted=False; reason="obstacle"
        if accepted and action!="wait":
            self.position=candidate
        self.steps+=1
        return {
            "accepted":accepted,
            "reason":reason,
            "position":[self.position[0],self.position[1]],
            "goal_reached":self.position==self.goal,
            "simulated":True,
            "side_effect_scope":"local_simulator_only",
        }


class GridWorldAdapter:
    def __init__(self, world: GridWorld) -> None:
        if not isinstance(world,GridWorld):
            raise ValueError("GridWorldAdapter requires GridWorld")
        self.world=world

    def read(self) -> SensorFrame:
        return self.world.observe()

    def act(self, action: str, *, authorization_ref: str) -> Mapping[str,Any]:
        return self.world.act(action,authorization_ref=authorization_ref)


@dataclass
class EmbodiedRuntime:
    sensor: SensorAdapter
    actuator: ActionAdapter
    max_steps_per_episode: int = 64
    physical_actuation_enabled: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.max_steps_per_episode,bool) or not isinstance(self.max_steps_per_episode,int) or not 1<=self.max_steps_per_episode<=256:
            raise ValueError("max_steps_per_episode must be between 1 and 256")
        if self.physical_actuation_enabled is not False:
            raise ValueError("physical actuation cannot be enabled by this reference runtime")

    @staticmethod
    def _plan(
        start: tuple[int,int], goal: tuple[int,int], blocked: set[tuple[int,int]],
        width: int, height: int,
    ) -> list[str] | None:
        queue=deque([(start,[])])
        seen={start}
        actions={"north":(0,-1),"south":(0,1),"east":(1,0),"west":(-1,0)}
        while queue:
            position,path=queue.popleft()
            if position==goal:
                return path
            for name,(dx,dy) in actions.items():
                nxt=(position[0]+dx,position[1]+dy)
                if nxt in seen or nxt in blocked:
                    continue
                if not (0 <= nxt[0] < width and 0 <= nxt[1] < height):
                    continue
                seen.add(nxt)
                queue.append((nxt,path+[name]))
        return None

    def run_navigation_episode(self) -> dict[str,Any]:
        trace: list[EmbodiedStep]=[]
        for index in range(self.max_steps_per_episode):
            frame=self.sensor.read()
            values=frame.values
            if frame.simulated is not True:
                raise ValueError("real sensor adapter is not enabled in this reference runtime")
            position=tuple(values["position"])
            goal=tuple(values["goal"])
            if position==goal:
                return {
                    "success":True,"steps":index,"trace":[asdict(x) for x in trace],
                    "final_observation":asdict(frame),"simulated":True,
                }
            blocked=set()
            width,height=values["world_size"]
            # Re-plan with a conservative known obstacle set from the world sensor.
            for action,is_blocked in values["nearby_obstacles"].items():
                if is_blocked:
                    dx,dy=GridWorld.ACTIONS[action]
                    blocked.add((position[0]+dx,position[1]+dy))
            path=self._plan(position,goal,blocked,width,height)
            if not path:
                return {"success":False,"reason":"no_safe_path","trace":[asdict(x) for x in trace],"simulated":True}
            action=path[0]
            result=self.actuator.act(action,authorization_ref="bounded-simulation-episode")
            trace.append(EmbodiedStep(frame,action,result,index+1))
            if result.get("accepted") is not True:
                # Re-observe after a rejected action instead of blindly repeating.
                continue
        final=self.sensor.read()
        return {
            "success":tuple(final.values["position"])==tuple(final.values["goal"]),
            "reason":"step_budget_exhausted",
            "trace":[asdict(x) for x in trace],
            "final_observation":asdict(final),
            "simulated":True,
        }
