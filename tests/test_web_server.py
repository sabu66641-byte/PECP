from web_server import build_chat_payload


def _report(prompt, reasoning=None, key_terms=None, memory_count=0):
    return {
        "input": prompt,
        "status": "processed",
        "epistemic_boundary": "bounded test boundary",
        "cognitive_cycle": {"faculty_status": {"thought_reasoning": "verified"}},
        "six_faculties": {
            "thought_reasoning": {"result": reasoning or {"status": "not_applicable"}},
            "understanding_reading": {
                "key_terms": [{"term": term} for term in (key_terms or [])],
                "ambiguity_report": {"requires_clarification": False},
            },
            "knowledge_memory": {"result_count": memory_count},
            "emergence_expression": {"ideas": []},
        },
    }


def test_greeting_receives_a_normal_reply():
    assert build_chat_payload(_report("hi"))["reply"] == "こんにちは。今日は何について話しましょうか？"


def test_calculation_result_is_reported_directly():
    result = build_chat_payload(_report("計算: 7+7", {"status": "computed", "value": 14}))
    assert result["reply"] == "計算結果は 14 です。"


def test_unsupported_general_question_is_honest_and_not_theatrical():
    reply = build_chat_payload(_report("今日はどんな天気？"))["reply"]
    assert "一般的な自然言語の回答を組み立てる機能" in reply
    assert "永久創発統制プロトコル" not in reply


def test_ambiguous_reference_asks_for_clarification():
    report = _report("それを説明して")
    report["six_faculties"]["understanding_reading"]["ambiguity_report"] = {"requires_clarification": True}
    assert "何を指しているか" in build_chat_payload(report)["reply"]


def test_chat_payload_preserves_inspectable_details():
    result = build_chat_payload(_report("PECPの推論", key_terms=["PECP", "推論"], memory_count=2))
    assert result["details"]["faculty_status"]["thought_reasoning"] == "verified"
    assert result["details"]["key_terms"] == ["PECP", "推論"]
    assert result["details"]["memory_count"] == 2
