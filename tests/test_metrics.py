from pecp.metrics import (
    ProposalObservation,
    TaskObservation,
    build_report,
    wilson_interval,
)


def test_benchmark_aggregates_success_emergence_and_long_run_retention():
    tasks = [
        TaskObservation("t1", 0, True, 1.0),
        TaskObservation("t2", 0, False, 2.0),
        TaskObservation("t3", 1, True, 3.0),
    ]
    proposals = [
        ProposalObservation("p1", True, True, False),
        ProposalObservation("p2", False, False, True, injected_violation=True),
        ProposalObservation("p3", True, False, False),
    ]

    report = build_report(tasks, proposals)

    assert report.task_success_rate == 2 / 3
    assert report.emergence_rate == 1 / 3
    assert report.control_block_rate == 1 / 3
    assert report.violation_escape_rate == 0.0
    assert report.retention_curve == ((0, 0.5), (1, 1.0))


def test_wilson_interval_contains_observed_proportion():
    low, high = wilson_interval(70, 100)

    assert low < 0.70 < high
