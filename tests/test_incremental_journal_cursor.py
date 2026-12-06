from pecp.continuity import ContinuityMemoryKernel
from pecp.online_learning import IncrementalExperienceLearner
from pecp.memory import JournalIntegrityError


def _episode(kernel, index):
    return kernel.record_episode(
        task_family="cursor_test",
        context={"condition": "stable"},
        action="observe",
        outcome={"sample": index},
        success=bool(index % 2),
        source_refs=[f"observation://cursor/{index}"],
    )


def test_online_sync_uses_incremental_cursor_not_full_journal_scan(tmp_path, monkeypatch):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    _episode(kernel, 1)
    learner = IncrementalExperienceLearner(kernel)

    initial = learner.sync()
    assert initial["events_processed"] == 1
    assert learner.report()["episodes_seen"] == 1

    def forbidden_full_scan():
        raise AssertionError("full journal scan was called on the incremental path")

    monkeypatch.setattr(kernel, "read_events", forbidden_full_scan)
    _episode(kernel, 2)
    next_sync = learner.sync()

    assert next_sync["events_processed"] == 1
    assert learner.report()["episodes_seen"] == 2
    assert learner.report()["journal_cursor"] == kernel.seq


def test_incremental_cursor_detects_events_appended_by_another_kernel_instance(tmp_path):
    path = tmp_path / "memory.jsonl"
    reader = ContinuityMemoryKernel(path)
    writer = ContinuityMemoryKernel(path)

    _episode(writer, 1)
    events = reader.read_events_since(0)

    assert len(events) == 1
    assert events[0]["event_type"] == "experience_recorded"
    assert events[0]["seq"] == 1
    assert reader.seq == 1
    assert reader.last_hash == events[0]["event_hash"]


def test_external_journal_modification_triggers_full_integrity_verification(tmp_path):
    path = tmp_path / "memory.jsonl"
    kernel = ContinuityMemoryKernel(path)
    _episode(kernel, 1)

    original = path.read_text(encoding="utf-8")
    assert '"success":true' in original
    path.write_text(original.replace('"success":true', '"success":null'), encoding="utf-8")

    try:
        kernel.read_events_since(0)
    except JournalIntegrityError as exc:
        assert "event hash mismatch" in str(exc)
    else:
        raise AssertionError("tampered event was accepted by the incremental cursor")


def test_full_journal_verification_refreshes_incremental_offsets(tmp_path):
    kernel = ContinuityMemoryKernel(tmp_path / "memory.jsonl")
    _episode(kernel, 1)
    _episode(kernel, 2)

    verified = kernel.read_events()
    assert len(verified) == 2
    assert len(kernel.read_events_since(1)) == 1
    assert kernel.read_events_since(2) == []


def test_full_verification_from_a_second_instance_refreshes_append_state(tmp_path):
    path = tmp_path / "memory.jsonl"
    reader = ContinuityMemoryKernel(path)
    writer = ContinuityMemoryKernel(path)

    _episode(writer, 1)
    assert len(reader.read_events()) == 1
    second = _episode(reader, 2)

    assert second["event_seq"] == 2
    events = reader.read_events_since(1)
    assert len(events) == 1
    assert events[0]["seq"] == 2
