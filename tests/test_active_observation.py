from pecp.runtime import PECPRuntime


class DeterministicObservationAdapter:
    adapter_id = "fixture_observer"
    task_families = {"simulation"}

    def __init__(self, source_ref="observation://adapter/simulation/1"):
        self.source_ref = source_ref
        self.requests = []

    def observe(self, request):
        self.requests.append(request)
        return {
            "action": request["action_to_measure"],
            "context": {"condition": "warm"},
            "outcome": {"measured_state": "stable"},
            "success": True,
            "source_refs": [self.source_ref],
        }


def _seed(runtime):
    runtime.record_experience(
        task_family="simulation",
        context={"condition": "warm"},
        action="observe_state",
        outcome={"measured_state": "stable"},
        success=True,
        source_refs=["observation://seed/simulation/1"],
    )


def test_registered_adapter_collects_a_passive_measurement_and_updates_pep(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    _seed(runtime)
    adapter = DeterministicObservationAdapter()

    registration = runtime.register_observation_adapter(adapter)
    assert registration["status"] == "registered"
    assert registration["authority"] == "passive_observation_only"

    report = runtime.run_active_observation_cycle(max_observations=1)

    assert report["status"] == "collected"
    assert report["collected"] == 1
    assert report["results"][0]["status"] == "experience_integrated"
    assert len(adapter.requests) == 1
    assert adapter.requests[0]["task_family"] == "simulation"
    assert adapter.requests[0]["action_to_measure"] == "observe_state"
    assert adapter.requests[0]["purpose"] == "reduce_uncertainty_using_a_new_passive_observation"
    assert runtime.online_learning_report()["episodes_seen"] == 2


def test_duplicate_observation_source_is_rejected_without_inflating_learning(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    _seed(runtime)
    adapter = DeterministicObservationAdapter()
    runtime.register_observation_adapter(adapter)

    first = runtime.run_active_observation_cycle(max_observations=1)
    second = runtime.run_active_observation_cycle(max_observations=1)

    assert first["collected"] == 1
    assert second["collected"] == 0
    assert second["results"][0]["status"] == "observation_rejected"
    assert "already_observed" in second["results"][0]["reason"]
    assert runtime.online_learning_report()["episodes_seen"] == 2


def test_adapter_cannot_report_a_different_action_than_requested(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    _seed(runtime)

    class MismatchedAdapter(DeterministicObservationAdapter):
        def observe(self, request):
            result = super().observe(request)
            result["action"] = "unrequested_action"
            return result

    runtime.register_observation_adapter(MismatchedAdapter())
    report = runtime.run_active_observation_cycle(max_observations=1)

    assert report["collected"] == 0
    assert report["results"][0]["status"] == "observation_rejected"
    assert "must_match_requested_action" in report["results"][0]["reason"]
    assert runtime.online_learning_report()["episodes_seen"] == 1


def test_unregistered_adapters_are_never_used(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    _seed(runtime)
    report = runtime.run_active_observation_cycle(max_observations=1)

    assert report["status"] == "no_adapters_registered"
    assert report["collected"] == 0
    assert report["adapter_registry"]["registered_adapter_count"] == 0


def test_continuous_runtime_cycle_uses_registered_observation_adapter(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    _seed(runtime)
    runtime.register_observation_adapter(DeterministicObservationAdapter())

    report = runtime.run_once(max_observations=1)

    assert report["active_observations"]["collected"] == 1
    assert report["active_observations"]["results"][0]["status"] == "experience_integrated"
    assert report["online_learning"]["episodes_seen"] >= 2


def test_adapter_registry_freezes_declared_task_scope(tmp_path):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    adapter = DeterministicObservationAdapter()
    runtime.register_observation_adapter(adapter)

    adapter.task_families = {"different_family"}

    assert runtime.observation_adapters.match("simulation") is not None
    assert runtime.observation_adapters.match("different_family") is None


def test_persistence_errors_are_not_hidden_as_adapter_rejections(tmp_path, monkeypatch):
    runtime = PECPRuntime(str(tmp_path / "memory.jsonl"))
    _seed(runtime)
    runtime.register_observation_adapter(DeterministicObservationAdapter())

    def fail_persistence(**kwargs):
        raise RuntimeError("journal_failure")

    monkeypatch.setattr(runtime, "record_experience", fail_persistence)
    try:
        runtime.run_active_observation_cycle(max_observations=1)
    except RuntimeError as exc:
        assert "journal_failure" in str(exc)
    else:
        raise AssertionError("persistence failure was swallowed")
