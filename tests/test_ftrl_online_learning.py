from pecp.runtime import PECPRuntime


def _measure(runtime, index, weather, load, action, success):
    runtime.record_experience(
        task_family="forecasting",
        context={"weather": weather, "load": load},
        action=action,
        outcome={"measured": success, "sample": index},
        success=success,
        source_refs=[f"observation://ftrl/{index}"],
    )


def test_ftrl_online_model_generalizes_to_an_unseen_context_combination(tmp_path):
    path = tmp_path / "memory.jsonl"
    runtime = PECPRuntime(str(path))
    index = 0

    # The label depends on the interaction between action and weather.
    # Load is independently varied, and "medium" is held out for evaluation.
    for repeat in range(30):
        load = "high" if repeat % 2 else "low"
        for weather in ("rain", "dry"):
            for action in ("adaptive", "fixed"):
                success = (
                    (weather == "rain" and action == "adaptive")
                    or (weather == "dry" and action == "fixed")
                )
                _measure(runtime, index, weather, load, action, success)
                index += 1

    adaptive = runtime.predict_outcome(
        "forecasting", {"weather": "rain", "load": "medium"}, "adaptive"
    )
    fixed = runtime.predict_outcome(
        "forecasting", {"weather": "rain", "load": "medium"}, "fixed"
    )

    assert adaptive["method"] == "ftrl_proximal_online_logistic"
    assert fixed["method"] == "ftrl_proximal_online_logistic"
    assert adaptive["probability"] > 0.65
    assert fixed["probability"] < 0.35
    assert adaptive["probability"] > fixed["probability"]
    assert adaptive["epistemic_boundary"] == "predictive_association_not_causal_effect"

    report = runtime.online_learning_report()
    model = report["online_predictor"]
    assert model["name"] == "FTRL-Proximal sparse logistic regression"
    assert model["updates"] == 120
    assert model["retraining_required"] is False
    assert report["forecast_methods"]["ftrl_proximal_online_logistic"]["prediction_count"] > 0


def test_ftrl_state_reconstructs_deterministically_after_restart(tmp_path):
    path = tmp_path / "memory.jsonl"
    runtime = PECPRuntime(str(path))
    index = 0
    for repeat in range(20):
        for weather, action, success in (
            ("rain", "adaptive", True),
            ("rain", "fixed", False),
            ("dry", "adaptive", False),
            ("dry", "fixed", True),
        ):
            _measure(runtime, index, weather, "high" if repeat % 2 else "low", action, success)
            index += 1

    before = runtime.predict_outcome(
        "forecasting", {"weather": "rain", "load": "medium"}, "adaptive"
    )
    restarted = PECPRuntime(str(path))
    after = restarted.predict_outcome(
        "forecasting", {"weather": "rain", "load": "medium"}, "adaptive"
    )

    assert before["method"] == "ftrl_proximal_online_logistic"
    assert after["method"] == "ftrl_proximal_online_logistic"
    assert after["probability"] == before["probability"]
    assert restarted.online_learning_report()["online_predictor"]["updates"] == 80


def test_ftrl_feature_hashing_is_stable_and_vector_is_bounded():
    from pecp.online_learning import (
        FTRL_DIMENSION,
        IncrementalExperienceLearner,
    )

    first = IncrementalExperienceLearner._ftrl_vector(
        "test_family",
        {"numeric": 12.5, "status": "stable", "nested": {"enabled": True}},
        "continue",
    )
    second = IncrementalExperienceLearner._ftrl_vector(
        "test_family",
        {"numeric": 12.5, "status": "stable", "nested": {"enabled": True}},
        "continue",
    )
    assert first == second
    assert len(first) <= 1 + 3 + 3 * 24
    assert all(0 <= index < FTRL_DIMENSION for index in first)
    assert all(-1.0 <= value <= 1.0 for value in first.values())
