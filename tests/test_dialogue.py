from pecp.dialogue import PECPDialogue, _extractive_summary, _intent


class MemoryKernel:
    def __init__(self):
        self.events = []

    def read_events(self):
        return list(self.events)

    def _append(self, event_type, payload, actor):
        self.events.append({"event_type": event_type, "payload": payload, "actor": actor})


def report(prompt, *, reasoning=None, trusted=None, ideas=None):
    return {
        "input": prompt,
        "status": "processed",
        "cognitive_cycle": {"faculty_status": {"thought_reasoning": "verified"}},
        "six_faculties": {
            "thought_reasoning": {"result": reasoning or {"status": "not_applicable"}},
            "understanding_reading": {
                "key_terms": [{"term": "会話"}, {"term": "文脈"}],
                "extractive_summary": "",
                "ambiguity_report": {"requires_clarification": False},
            },
            "knowledge_memory": {"results": trusted or [], "result_count": len(trusted or [])},
            "emergence_expression": {"ideas": ideas or []},
            "governance_judgement": {"recommendations_are_advisory": True},
            "self_subjectivity": {"self_model": {"version": 1}},
        },
    }


def test_intent_router_distinguishes_summary_rewrite_and_followup():
    assert _intent("次の文章を要約して: 文章") == "summarize"
    assert _intent("この文章を推敲して: 文章") == "rewrite"
    assert _intent("それをもっと詳しく") == "follow_up"


def test_extractive_summary_uses_source_sentences_without_inventing():
    text = "短い導入です。PECPは文脈を保存します。文脈は次の回答に利用されます。最後に根拠を確認します。"
    summary = _extractive_summary(text, limit=2)
    assert summary
    assert all(sentence in text for sentence in summary.splitlines())
    assert len(summary.splitlines()) == 2


def test_session_history_keeps_user_and_assistant_turns_persistently():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    dialogue.record_turn(kernel, "session-a", "PECPの記憶について", "履歴を保存します。", "question")
    history = dialogue.history(kernel, "session-a")
    assert len(history) == 1
    assert history[0]["user"] == "PECPの記憶について"
    assert history[0]["assistant"] == "履歴を保存します。"


def test_context_preparation_includes_prior_assistant_messages():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    dialogue.record_turn(kernel, "session-a", "会話履歴を保存する", "サーバー側のジャーナルに記録します。", "statement")
    context = dialogue.prepare_context(kernel, "それはどこに残る？", "session-a")
    assert "会話履歴を保存する" in context["prior_text"]
    assert "サーバー側のジャーナルに記録します" in context["prior_text"]


def test_followup_response_uses_previous_turn_and_asks_one_targeted_question():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    dialogue.record_turn(kernel, "session-a", "永続メモリの構造", "追記型ジャーナルです。", "question")
    context = dialogue.prepare_context(kernel, "それを詳しく", "session-a")
    result = dialogue.compose("それを詳しく", report("それを詳しく"), context)
    assert "永続メモリの構造" in result["reply"]
    assert "追記型ジャーナル" in result["reply"]
    assert "どの部分を詳しく扱うか" not in result["reply"]
    assert "永続メモリ" in result["reply"]
    assert result["details"]["confidence"]["basis"]


def test_multi_condition_request_is_decomposed_without_claiming_validation():
    prompt = "次を実装してください。\n- 会話履歴を保存する\n- PCでサイドバーを閉じられる\n- スマホの背景を暗くしすぎない"
    result = PECPDialogue().compose(prompt, report(prompt))
    assert "1. 次を実装してください。" in result["reply"]
    assert "会話履歴を保存する" in result["reply"]
    assert "実行可能性" in result["reply"] and "検証していません" in result["reply"]
    assert result["details"]["confidence"]["level"] == "medium"


def test_question_can_use_provenance_backed_trusted_memory():
    trusted = [{
        "memory_type": "trusted_semantic",
        "content": "PECPの会話記録は追記型ジャーナルに保存されます。",
        "source_refs": ["memory://record/1"],
        "similarity": 0.85,
    }]
    result = PECPDialogue().compose("PECPの会話記録はどこに保存されますか？", report("PECPの会話記録はどこに保存されますか？", trusted=trusted))
    assert "追記型ジャーナル" in result["reply"]
    assert result["details"]["evidence_refs"] == ["memory://record/1"]
    assert result["details"]["confidence"]["level"] == "medium"


def test_unverified_candidate_memory_is_not_treated_as_evidence():
    candidate = [{
        "memory_type": "candidate_theory",
        "content": "A proposed theory",
        "source_refs": ["memory://candidate/1"],
        "trusted_fact": False,
        "similarity": 0.99,
    }]
    result = PECPDialogue().compose("この理論は正しいですか？", report("この理論は正しいですか？", trusted=candidate))
    assert "十分な根拠" in result["reply"] or "根拠" in result["reply"]
    assert result["details"]["evidence_refs"] == []


def test_verified_formal_result_is_reported_with_verification_status():
    reasoning = {"status": "proved", "value": "P -> P", "verification": {"valid": True}}
    result = PECPDialogue().compose("証明してください", report("証明してください", reasoning=reasoning))
    assert "独立検証: 有効" in result["reply"]
    assert result["details"]["confidence"]["verified"] is True


def test_summary_response_is_extractive_and_discloses_method():
    prompt = "次の文章を要約して: PECPは会話履歴を保存します。履歴は次の回答に利用されます。根拠がない場合は回答を保留します。"
    result = PECPDialogue().compose(prompt, report(prompt))
    assert "要点は次のとおり" not in result["reply"]
    assert "PECPは会話履歴を保存します" in result["reply"]
    assert "新しい事実は追加していません" in result["details"]["confidence"]["basis"]


def test_rewrite_response_does_not_claim_semantic_or_fact_checking():
    prompt = "文章を推敲して: これは  テスト です。。"
    result = PECPDialogue().compose(prompt, report(prompt))
    assert "これは テスト です。" in result["reply"]
    assert result["reply"].startswith("これは テスト です。")
    assert result["details"]["confidence"]["verified"] is False


def test_response_includes_trace_of_six_faculties():
    result = PECPDialogue().compose("こんにちは", report("こんにちは"))
    used = result["details"]["faculty_use"]
    assert set(used) == {
        "understanding_reading", "thought_reasoning", "knowledge_memory",
        "emergence_expression", "governance_judgement", "self_subjectivity",
    }


def test_cross_session_history_is_not_injected_into_live_dialogue():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    dialogue.record_turn(kernel, "session-old", "PECPの会話履歴を永続保存する設計", "以前はジャーナル形式を検討しました。", "request")
    context = dialogue.prepare_context(kernel, "PECPの会話履歴を永続保存する方法", "session-new")
    assert context["related_conversations"] == []
    assert "以前はジャーナル形式" not in context["prior_text"]
    result = dialogue.compose("PECPの会話履歴を永続保存する方法", report("PECPの会話履歴を永続保存する方法"), context)
    assert "関連する記録が見つかりました" not in result["reply"]
    assert result["details"]["related_conversation_count"] == 0


def test_correction_updates_the_current_conversation_assumption():
    dialogue = PECPDialogue()
    previous = {"user": "Aの話", "assistant": "Aとして理解しました。"}
    result = dialogue.compose(
        "いや、Bの話です。",
        report("いや、Bの話です。"),
        {"turns": [previous], "related_conversations": []},
    )
    assert "Bの話です" in result["reply"]
    assert "取り違えていました" in result["reply"]


def test_acknowledgement_does_not_trigger_an_unnecessary_followup_question():
    result = PECPDialogue().compose("なるほど", report("なるほど"))
    assert result["reply"] in {"わかりました。", "了解しました。"}
    assert "何について" not in result["reply"]


def test_certain_coreference_candidate_is_used_for_followup():
    previous = {"user": "PECPの会話履歴について", "assistant": "履歴を検索して文脈を引き継ぎます。"}
    report_data = report("それをもっと詳しく")
    report_data["six_faculties"]["understanding_reading"]["persistent_context"] = {
        "coreference_hypothesis": {
            "selected_candidate": "会話履歴",
            "candidate_details": [{"term": "会話履歴", "ranking_strength": 0.95}],
        }
    }
    result = PECPDialogue().compose(
        "それをもっと詳しく",
        report_data,
        {"turns": [previous], "related_conversations": []},
    )
    assert "会話履歴" in result["reply"]
    assert "どの部分を詳しく扱うか" not in result["reply"]


def test_small_talk_has_a_direct_answer():
    result = PECPDialogue().compose("元気？", report("元気？"))
    assert "正常に応答できています" in result["reply"]



def test_browser_local_transcript_rehydrates_context_after_empty_server_journal():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    client_history = [
        {"role": "user", "text": "PECPの会話履歴を保存したい"},
        {"role": "assistant", "text": "端末側の履歴とサーバーの記憶は別に保存されます。"},
    ]
    context = dialogue.prepare_context(
        kernel,
        "それは再起動後も残る？",
        "session-after-restart",
        client_history=client_history,
    )
    assert context["history_source"] == "browser_local_context"
    assert context["turns"][-1]["user"] == "PECPの会話履歴を保存したい"
    assert context["turns"][-1]["assistant"] == "端末側の履歴とサーバーの記憶は別に保存されます。"
    assert "未検証の会話文脈" in context["prior_text"]


def test_browser_history_is_bounded_and_ignores_unknown_roles():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    client_history = [
        {"role": "system", "text": "must be ignored"},
        {"role": "user", "text": "A" * 4_000},
        {"role": "assistant", "text": "B" * 4_000},
    ]
    context = dialogue.prepare_context(
        kernel,
        "次の話",
        "session-bounded",
        client_history=client_history,
    )
    assert len(context["turns"]) == 1
    assert context["turns"][0]["user"] == "A" * 2_000
    assert context["turns"][0]["assistant"] == "B" * 2_000


def test_server_journal_and_browser_history_are_deduplicated():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    dialogue.record_turn(kernel, "session-merge", "前の質問", "前の回答", "question")
    context = dialogue.prepare_context(
        kernel,
        "続き",
        "session-merge",
        client_history=[
            {"role": "user", "text": "前の質問"},
            {"role": "assistant", "text": "前の回答"},
        ],
    )
    matches = [turn for turn in context["turns"] if turn["user"] == "前の質問"]
    assert len(matches) == 1
    assert context["history_source"] == "server_journal_plus_browser_context"


def test_small_talk_does_not_describe_internal_context_processing():
    result = PECPDialogue().compose("何してる？", report("何してる？"))
    assert result["reply"] == "今はここで、あなたの話を聞いています。"
    assert "前の会話とのつながり" not in result["reply"]


def test_short_statement_does_not_announce_a_related_topic():
    previous = {"user": "前の話題", "assistant": "前の回答"}
    result = PECPDialogue().compose(
        "そうなんだ",
        report("そうなんだ"),
        {"turns": [previous], "related_conversations": []},
    )
    assert "とのつながりを確認しました" not in result["reply"]



def test_greeting_invites_a_natural_next_turn():
    result = PECPDialogue().compose("こんにちは", report("こんにちは"))
    assert result["reply"].startswith("こんにちは。")
    assert "何を一緒に進めましょうか" in result["reply"]
    assert "手伝えます" in result["reply"]


def test_ee_is_not_assumed_to_be_affirmative_without_a_closed_question():
    result = PECPDialogue().compose(
        "ええ",
        report("ええ"),
        {"turns": [{"user": "今日はどうでしたか？", "assistant": "どんなことがありましたか？"}]},
    )
    assert result["details"]["intent"] == "acknowledgement"
    assert "肯定・否定の結論は付与していません" in result["details"]["confidence"]["basis"]


def test_ee_is_affirmative_after_a_closed_yes_no_question():
    previous = {"user": "変更を進めてもよいですか？", "assistant": "この設定で進めてもよろしいですか？"}
    result = PECPDialogue().compose(
        "ええ",
        report("ええ"),
        {"turns": [previous], "related_conversations": []},
    )
    assert result["details"]["intent"] == "affirmative"
    assert result["reply"] == "はい、その前提で進めます。"


def test_ee_question_mark_is_not_read_as_affirmation():
    result = PECPDialogue().compose("ええ？", report("ええ？"))
    assert result["details"]["intent"] == "question"


def test_iie_is_negative_after_a_closed_yes_no_question():
    previous = {"user": "変更してよいですか？", "assistant": "この案で進めてもよろしいですか？"}
    result = PECPDialogue().compose(
        "いいえ",
        report("いいえ"),
        {"turns": [previous], "related_conversations": []},
    )
    assert result["details"]["intent"] == "negative_answer"
    assert "前提にせず" in result["reply"]


def test_english_yes_is_contextual_after_a_closed_question():
    previous = {"user": "Should I apply this change?", "assistant": "Would you like me to proceed with this setting?"}
    result = PECPDialogue().compose(
        "yes",
        report("yes"),
        {"turns": [previous], "related_conversations": []},
    )
    assert result["details"]["intent"] == "affirmative"


def test_english_yes_is_not_assumed_after_an_open_question():
    previous = {"user": "What would you like to do?", "assistant": "What should we work on next?"}
    result = PECPDialogue().compose(
        "yeah",
        report("yeah"),
        {"turns": [previous], "related_conversations": []},
    )
    assert result["details"]["intent"] == "acknowledgement"



def test_ee_answers_colloquial_polar_question_as_affirmative():
    previous = {"user": "この変更でよい？", "assistant": "この方向で進めていい？"}
    result = PECPDialogue().compose(
        "ええ", report("ええ"), {"turns": [previous], "related_conversations": []}
    )
    assert result["details"]["intent"] == "affirmative"


def test_ee_after_open_どう_question_remains_noncommittal():
    previous = {"user": "どう思いますか？", "assistant": "この案についてどう思いますか？"}
    result = PECPDialogue().compose(
        "ええ", report("ええ"), {"turns": [previous], "related_conversations": []}
    )
    assert result["details"]["intent"] == "acknowledgement"


def test_qualified_short_reply_preserves_uncertainty():
    previous = {"user": "この案で進めますか？", "assistant": "この案で進めてよいですか？"}
    result = PECPDialogue().compose(
        "場合による", report("場合による"), {"turns": [previous], "related_conversations": []}
    )
    assert result["details"]["intent"] == "qualified_answer"
    assert "条件付き" in result["reply"]


def test_informal_iie_is_negative_after_colloquial_polar_question():
    previous = {"user": "これでいい？", "assistant": "このまま進めていい？"}
    result = PECPDialogue().compose(
        "いや", report("いや"), {"turns": [previous], "related_conversations": []}
    )
    assert result["details"]["intent"] == "negative_answer"



def test_greetings_match_language_and_time_of_day():
    morning = PECPDialogue().compose("おはよう", report("おはよう"))
    evening = PECPDialogue().compose("こんばんは", report("こんばんは"))
    english = PECPDialogue().compose("hello", report("hello"))
    assert morning["reply"].startswith("おはようございます。")
    assert evening["reply"].startswith("こんばんは。")
    assert english["reply"].startswith("Hello.")
    assert "What can I help you with today?" in english["reply"]



def test_ee_after_open_topic_fragment_is_not_assumed_affirmative():
    for prior in ("この件について？", "その言葉の意味は？", "この仕組みを説明して？"):
        result = PECPDialogue().compose(
            "ええ",
            report("ええ"),
            {"turns": [{"user": "質問", "assistant": prior}], "related_conversations": []},
        )
        assert result["details"]["intent"] == "acknowledgement", prior
