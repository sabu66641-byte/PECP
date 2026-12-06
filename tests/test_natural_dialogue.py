

def test_short_statement_does_not_announce_related_conversation_search():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    dialogue.record_turn(kernel, "session-a", "以前の話題について", "前の回答です。", "statement")
    context = dialogue.prepare_context(kernel, "そうなんだ", "session-b")
    result = dialogue.compose("そうなんだ", report("そうなんだ"), context)
    assert "関連する記録が見つかりました" not in result["reply"]
    assert "とのつながりを確認しました" not in result["reply"]
    assert "前の話題" not in result["reply"]


def test_small_talk_does_not_describe_internal_context_processing():
    dialogue = PECPDialogue()
    result = dialogue.compose("何してる？", report("何してる？"), {})
    assert "会話とのつながりを整理しています" not in result["reply"]
    assert "あなたの話にはそのまま対応できます" in result["reply"]


def test_related_history_question_asks_about_user_goal_without_exposing_search():
    kernel = MemoryKernel()
    dialogue = PECPDialogue()
    dialogue.record_turn(kernel, "session-old", "PECPの会話設計について", "文脈を保つ設計です。", "statement")
    context = dialogue.prepare_context(kernel, "PECPの会話設計はどう？", "session-new")
    result = dialogue.compose("PECPの会話設計はどう？", report("PECPの会話設計はどう？"), context)
    assert "関連する記録が見つかりました" not in result["reply"]
    assert "以前の会話" not in result["reply"]
    assert "知りたい部分" in result["reply"]
