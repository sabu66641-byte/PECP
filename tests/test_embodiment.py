import pytest

from pecp.embodiment import EmbodiedRuntime, GridWorld, GridWorldAdapter


def test_gridworld_runs_perception_planning_action_feedback_loop():
    world=GridWorld(
        width=6,height=6,start=(0,0),goal=(4,4),
        obstacles=((1,0),(1,1),(1,2),(3,3)),
    )
    adapter=GridWorldAdapter(world)
    runtime=EmbodiedRuntime(adapter,adapter,max_steps_per_episode=64)
    report=runtime.run_navigation_episode()
    assert report["success"] is True
    assert report["simulated"] is True
    assert len(report["trace"])>0
    assert report["final_observation"]["values"]["goal_reached"] is True
    assert all(item["result"]["side_effect_scope"]=="local_simulator_only" for item in report["trace"])


def test_embodiment_rejects_physical_actuation_enablement():
    world=GridWorld()
    adapter=GridWorldAdapter(world)
    with pytest.raises(ValueError,match="physical actuation"):
        EmbodiedRuntime(adapter,adapter,physical_actuation_enabled=True)


def test_world_sensor_marks_boundaries_as_obstacles_and_planner_stays_bounded():
    world=GridWorld(width=3,height=3,start=(0,0),goal=(2,2))
    frame=world.observe()
    assert frame.values["nearby_obstacles"]["north"] is True
    adapter=GridWorldAdapter(world)
    runtime=EmbodiedRuntime(adapter,adapter,max_steps_per_episode=20)
    report=runtime.run_navigation_episode()
    assert report["success"] is True
    assert len(report["trace"])<=20
