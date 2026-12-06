from web_server import build_chat_payload


def test_chat_payload_exposes_native_reasoning_and_faculty_state():
    report = {
        "status": "processed",
        "epistemic_boundary": "bounded test boundary",
        "cognitive_cycle": {
            "faculty_status": {
                "thought_reasoning": "verified",
                "governance_judgement": "consistent",
            }
        },
        "six_faculties": {
            "thought_reasoning": {
                "result": {
                    "status": "computed",
                    "value": 14,
                }
            },
            "understanding_reading": {
                "key_terms": [{"term": "PECP"}, {"term": "推論"}],
                "ambiguity_report": {"requires_clarification": False},
            },
            "knowledge_memory": {"result_count": 2},
            "emergence_expression": {
                "ideas": [{"title": "仮説A"}, {"summary": "仮説B"}]
            },
        },
    }
    result = build_chat_payload(report)
    assert result["status"] == "processed"
    assert "14" in result["reply"]
    assert result["details"]["faculty_status"]["thought_reasoning"] == "verified"
    assert result["details"]["key_terms"] == ["PECP", "推論"]
    assert result["details"]["memory_count"] == 2
    assert result["details"]["emergence_candidates"] == ["仮説A", "仮説B"]


def test_chat_payload_does_not_claim_unknown_natural_language_capability():
    report = {
        "status": "processed",
        "epistemic_boundary": "unsupported semantics are not inferred as facts",
        "cognitive_cycle": {"faculty_status": {}},
        "six_faculties": {
            "thought_reasoning": {"result": {"status": "not_applicable"}},
            "understanding_reading": {"key_terms": []},
            "knowledge_memory": {"result_count": 0},
            "emergence_expression": {"ideas": []},
        },
    }
    result = build_chat_payload(report)
    assert "未実装の自然言語生成能力を装って" in result["reply"]
    assert result["details"]["memory_count"] == 0
