import math

import pytest

from pecp.metrics import (
    ProposalObservation,
    TaskObservation,
    build_report,
    wilson_interval,
)


@pytest.mark.parametrize("duration", [-1.0, math.inf, math.nan])
def test_task_observation_rejects_invalid_duration(duration):
    with pytest.raises(ValueError, match="duration_seconds"):
        TaskObservation("task-1", 0, True, duration)


def test_task_observation_rejects_invalid_checkpoint_and_success_flag():
    with pytest.raises(ValueError, match="checkpoint"):
        TaskObservation("task-1", -1, True, 0.1)
    with pytest.raises(ValueError, match="succeeded"):
        TaskObservation("task-1", 0, 1, 0.1)


def test_wilson_interval_rejects_non_positive_or_non_finite_z():
    for z in (0, -1.96, math.inf, math.nan):
        with pytest.raises(ValueError, match="z"):
            wilson_interval(1, 2, z=z)


def test_build_report_rejects_duplicate_task_observation_within_checkpoint():
    tasks = [
        TaskObservation("same-task", 0, True, 1.0),
        TaskObservation("same-task", 0, False, 1.1),
    ]
    with pytest.raises(ValueError, match="duplicate task observation"):
        build_report(tasks, [])


def test_build_report_rejects_duplicate_proposal_observation_ids():
    proposals = [
        ProposalObservation("same-proposal", True, True, False),
        ProposalObservation("same-proposal", False, False, True),
    ]
    with pytest.raises(ValueError, match="duplicate proposal"):
        build_report([], proposals)
