"""Conversation orchestration built around PECP's six-faculty runtime.

This module does not pretend to be a pretrained language model. It coordinates
PECP's implemented analysis, formal reasoning, memory, idea generation,
governance, and self-model into traceable conversational responses.
"""
from __future__ import annotations

from collections import Counter
import re
from typing import Any

MAX_HISTORY_TURNS = 16
MAX_RELATED_TURNS = 3
MAX_CONTEXT_CHARS = 12_000

_JA_STOP = {
    "です", "ます", "する", "した", "して", "いる", "ある", "こと", "もの",
    "これ", "それ", "ため", "よう", "など", "から", "まで", "ので", "けど",
    "そして", "また", "しかし", "なら", "では", "には", "として", "について",
    "this", "that", "with", "from", "into", "then", "there", "what", "when",
    "where", "which", "would", "could", "should", "have", "has", "are", "the",
}


def _tokens(text: str) -> list[str]:
    source = str(text or "").casefold()
    words = re.findall(r"[a-z0-9_]{2,}", source)
    for run in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", source):
        if len(run) == 1:
            words.append(run)
        else:
            words.extend(run[i:i + 2] for i in range(len(run) - 1))
    return [word for word in words if word not in _JA_STOP][:2_000]


def _text(value: Any, limit: int = 2_000) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()[:limit]
    return str(value).strip()[:limit]


def _similarity(query: str, candidate: str) -> float:
    left, right = set(_tokens(query)), set(_tokens(candidate))
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    cosine = overlap / ((len(left) * len(right)) ** 0.5)
    coverage = overlap / len(left)
    return round(0.65 * cosine + 0.35 * coverage, 4)


def _sentences(text: str) -> list[str]:
    return [
        part.strip()
        for part in re.split(r"(?<=[。！？.!?])\s*|[\r\n]+", text)
        if part.strip()
    ]


def _extractive_summary(text: str, limit: int = 4) -> str:
    """Select salient, non-redundant source sentences; never invent content."""
    sentences = _sentences(text)
    if len(sentences) <= limit:
        return "\n".join(sentences)
    document_frequency: Counter[str] = Counter()
    sentence_tokens: list[list[str]] = []
    for sentence in sentences:
        terms = list(dict.fromkeys(_tokens(sentence)))
        sentence_tokens.append(terms)
        document_frequency.update(terms)
    total = max(1, len(sentences))
    scored = []
    for index, (sentence, terms) in enumerate(zip(sentences, sentence_tokens)):
        if not terms:
            score = min(len(sentence), 100) / 1000
        else:
            score = sum(1.0 + (total / document_frequency[term]) ** 0.5 for term in terms)
            score /= max(1.0, len(terms) ** 0.5)
            score += min(len(sentence), 220) / 2_200
        scored.append((score, index, set(terms)))
    chosen: list[int] = []
    chosen_terms: set[str] = set()
    remaining = scored[:]
    while remaining and len(chosen) < limit:
        best = None
        best_value = float("-inf")
        for row in remaining:
            score, index, terms = row
            redundancy = len(terms & chosen_terms) / max(1, len(terms))
            value = score * (1.0 - 0.55 * redundancy)
            if value > best_value:
                best, best_value = row, value
        if best is None:
            break
        remaining.remove(best)
        chosen.append(best[1])
        chosen_terms.update(best[2])
    return "\n".join(sentences[index] for index in sorted(chosen))


def _is_yes_no_question(text: str) -> bool:
    """Classify a preceding turn as polar or open-ended, including colloquial forms."""
    source = _text(text, 600).rstrip()
    if not source.endswith(("?", "？")):
        return False
    body = source[:-1].strip().casefold()
    if not body:
        return False
    # Wh-forms and Japanese interrogative expressions request content, not yes/no.
    if re.search(
        r"(何|なに|誰|だれ|どこ|どんな|どう|どれ|どっち|どちら|いつ|なぜ|どうして|どうやって|どの|いくつ|いくら|どれくらい|どのくらい|いかが|what|which|who|where|when|why|how)",
        body,
    ):
        return False
    if re.search(
        r"(とは|って何|意味(?:は|を)|について|説明(?:して|してください)?|教えて|どういうこと|どういう意味|tell me about|explain|describe|give me)",
        body,
    ) or re.search(r"(?:は|とは|について|って)$", body):
        return False
    # A remaining question mark is treated as a polar question, including
    # omitted predicates ("これでいい？"). Ambiguous fragments stay non-committal.
    return True


def _short_reply_kind(prompt: str, previous: dict | None) -> str:
    """Resolve elliptical replies conservatively against the immediately prior assistant turn."""
    normalized = prompt.strip().casefold().strip("！!。．.？? ")
    if not normalized:
        return "other"
    negative = {"いいえ", "いや", "違う", "ちがう", "no", "nope", "nah"}
    affirmative = {
        "ええ", "はい", "うん", "そう", "そうだね", "そうですね", "もちろん",
        "もちろんです", "その通り", "そのとおり", "ok", "okay", "yeah",
        "yes", "yep", "sure", "absolutely", "当然", "承知しました",
    }
    qualified = {
        "たぶん", "おそらく", "場合による", "微妙", "わからない", "分からない",
        "maybe", "perhaps", "it depends", "not sure", "i don't know",
    }
    if normalized in qualified:
        return "qualified_answer"
    previous_assistant = _text((previous or {}).get("assistant"), 600)
    if normalized in negative and _is_yes_no_question(previous_assistant):
        return "negative_answer"
    if normalized in affirmative and _is_yes_no_question(previous_assistant):
        return "affirmative"
    return "acknowledgement"


def _intent(prompt: str, previous: dict | None = None) -> str:
    source = prompt.strip()
    lower = source.casefold()
    if re.fullmatch(r"(こんにちは|こんばんは|おはよう|やあ|hi|hello|hey)[！!。．\s]*", lower):
        return "greeting"
    if any(x in source for x in ("ありがとう", "助かった", "感謝")):
        return "thanks"
    previous_assistant = _text((previous or {}).get("assistant"), 600)
    if re.match(r"^(いや|違う|ちがう|そうじゃなく|それは違|訂正すると|正確には|前の説明は違)", source):
        if re.fullmatch(r"(いや|違う|ちがう)[！!。．.\s]*", lower) and _is_yes_no_question(previous_assistant):
            return "negative_answer"
        return "correction"
    short_reply = re.fullmatch(
        r"(ええ|はい|うん|そう|そうだね|そうですね|なるほど|わかった|分かった|了解|もちろん|もちろんです|その通り|そのとおり|たぶん|おそらく|場合による|微妙|わからない|分からない|ok|okay|yeah|yes|yep|sure|absolutely|maybe|perhaps|it depends|not sure|i don't know|いいえ|いや|no|nope|nah)[！!。．.\s]*",
        lower,
    )
    if short_reply:
        if source.rstrip().endswith(("?", "？")):
            return "question"
        return _short_reply_kind(source, previous)
    if any(x in source for x in ("要約", "まとめて", "要点を", "短くして")):
        return "summarize"
    if any(x in source for x in ("推敲", "校正", "添削", "言い換え", "書き直", "自然な文章に")):
        return "rewrite"
    if any(x in source for x in ("あなたは誰", "自己紹介", "何ができる", "能力は", "現在の機能")):
        return "self_description"
    if any(x in source for x in ("仮説", "アイデア", "案を出", "創発", "発想")):
        return "ideation"
    if any(x in source for x in ("構成", "整理して", "手順", "計画", "段階に")):
        return "organize"
    if any(x in source for x in ("比較", "違い", "どちらが", "どっちが")):
        return "compare"
    if any(x in source for x in ("詳しく", "もっと", "具体的に説明", "掘り下げ", "続けて", "その続き", "それは", "それを", "これを", "これは", "なぜそう")) and len(source) <= 160:
        return "follow_up"
    if source.count("\n") >= 2 or sum(source.count(mark) for mark in ("条件", "ただし", "必須", "優先", "なお")) >= 2:
        return "multi_condition"
    if any(x in source for x in ("元気？", "元気ですか", "何してる", "何をしてる", "調子どう")):
        return "small_talk"
    if any(x in source for x in ("？", "?", "なぜ", "どうして", "とは", "教えて", "説明して", "方法", "知りたい", "どのように")):
        return "question"
    if any(x in source for x in ("疲れた", "つらい", "しんどい", "不安", "怖い", "悲しい", "嬉しい", "うれしい", "楽しかった")):
        return "personal_share"
    return "request" if any(x in source for x in ("してください", "してほしい", "お願いします", "作って", "考えて", "実装")) else "statement"

def _body_after_instruction(prompt: str, intent: str) -> str:
    patterns = {
        "summarize": r"^\s*(?:次の文章を|この文章を|文章を)?\s*(?:要約して|要約してください|まとめて|まとめてください|要点をまとめて)\s*[:：\n]?\s*",
        "rewrite": r"^\s*(?:次の文章を|この文章を|文章を)?\s*(?:推敲して|校正して|添削して|自然な文章にして|書き直して|言い換えて)\s*[:：\n]?\s*",
    }
    pattern = patterns.get(intent)
    return re.sub(pattern, "", prompt, count=1, flags=re.IGNORECASE).strip() if pattern else prompt.strip()


def _requirements(prompt: str) -> list[str]:
    raw = re.split(
        r"[\r\n]+|(?<=[。！？])\s*|(?=ただし|また|さらに|なお|必ず|条件として|優先順位)",
        prompt,
    )
    rows: list[str] = []
    for item in raw:
        value = re.sub(r"^\s*(?:[-*・]|\d+[.)．、])\s*", "", item).strip()
        if value and value not in rows:
            rows.append(value[:500])
    return rows[:12]



def _context_focus(reading: dict, previous: dict | None) -> str:
    """Resolve a short reference only when the existing ranker is decisive."""
    state = reading.get("persistent_context", {}) if isinstance(reading, dict) else {}
    if not isinstance(state, dict):
        state = {}
    coreference = state.get("coreference_hypothesis", {})
    if isinstance(coreference, dict):
        selected = _text(coreference.get("selected_candidate"), 100)
        if selected:
            return selected
        candidates = coreference.get("candidate_details", [])
        if isinstance(candidates, list) and candidates:
            first = candidates[0] if isinstance(candidates[0], dict) else {}
            second = candidates[1] if len(candidates) > 1 and isinstance(candidates[1], dict) else {}
            strength = float(first.get("ranking_strength", 0.0) or 0.0)
            margin = strength - float(second.get("ranking_strength", 0.0) or 0.0)
            if strength >= 0.72 and margin >= 0.14:
                return _text(first.get("term"), 100)
    if previous:
        return _extractive_summary(_text(previous.get("user"), 1_000), limit=1)[:160]
    return ""


def _correction_payload(prompt: str) -> str:
    return re.sub(
        r"^\s*(?:いや、?|違う、?|そうじゃなく(?:て)?、?|訂正すると、?|正確には、?|前の説明は違って、?)",
        "",
        prompt,
        count=1,
    ).strip()


def _short_context(text: str, limit: int = 180) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(value) > limit:
        return value[:limit].rstrip("、。 ") + "…"
    return value


class PECPDialogue:
    """Persistent dialogue context plus six-faculty response orchestration."""

    @staticmethod
    def history(kernel: Any, session_id: str, limit: int = MAX_HISTORY_TURNS) -> list[dict]:
        found = []
        for event in reversed(kernel.read_events()[-20_000:]):
            if event.get("event_type") != "web_dialogue_turn_recorded":
                continue
            payload = event.get("payload", {})
            if payload.get("session_id") != session_id:
                continue
            if isinstance(payload.get("user"), str) and isinstance(payload.get("assistant"), str):
                found.append({
                    "user": payload["user"][:MAX_CONTEXT_CHARS],
                    "assistant": payload["assistant"][:MAX_CONTEXT_CHARS],
                    "intent": payload.get("intent", "unknown"),
                })
                if len(found) >= limit:
                    break
        return list(reversed(found))

    @staticmethod
    def related_history(kernel: Any, prompt: str, session_id: str, limit: int = MAX_RELATED_TURNS) -> list[dict]:
        matches = []
        for event in kernel.read_events()[-20_000:]:
            if event.get("event_type") != "web_dialogue_turn_recorded":
                continue
            payload = event.get("payload", {})
            other_session = payload.get("session_id")
            if not other_session or other_session == session_id:
                continue
            user_text = _text(payload.get("user"), MAX_CONTEXT_CHARS)
            score = _similarity(prompt, user_text)
            if score >= 0.16:
                matches.append({
                    "user": user_text,
                    "assistant": _text(payload.get("assistant"), MAX_CONTEXT_CHARS),
                    "session_id": other_session,
                    "similarity": score,
                })
        matches.sort(key=lambda item: (-item["similarity"], item["session_id"]))
        return matches[:limit]

    @staticmethod
    def _browser_history_turns(
        client_history: list[dict] | None,
    ) -> list[dict]:
        """Parse client-local chat messages as untrusted context, never as evidence."""
        if not isinstance(client_history, list):
            return []
        turns: list[dict] = []
        pending: dict | None = None
        for item in client_history[-16:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            text = item.get("text")
            if role not in {"user", "assistant"} or not isinstance(text, str):
                continue
            cleaned = text.strip().replace("\x00", "")[:2_000]
            if not cleaned:
                continue
            if role == "user":
                if pending:
                    turns.append(pending)
                pending = {
                    "user": cleaned,
                    "assistant": "",
                    "intent": "browser_local_context",
                    "provenance": "unverified_browser_transcript",
                }
            elif pending:
                pending["assistant"] = cleaned
                turns.append(pending)
                pending = None
        if pending:
            turns.append(pending)
        return turns[-MAX_HISTORY_TURNS:]

    def prepare_context(
        self,
        kernel: Any,
        prompt: str,
        session_id: str,
        client_history: list[dict] | None = None,
    ) -> dict:
        journal_turns = self.history(kernel, session_id)
        browser_turns = self._browser_history_turns(client_history)
        browser_keys = {
            (turn["user"], turn["assistant"])
            for turn in browser_turns
        }
        older_journal_turns = [
            turn for turn in journal_turns
            if (turn["user"], turn["assistant"]) not in browser_keys
        ]
        turns = (older_journal_turns + browser_turns)[-MAX_HISTORY_TURNS:]
        # Live dialogue uses only this session's transcript. Cross-session
        # lexical matching caused intrusive, canned "related conversation" replies.
        related: list[dict] = []
        context_parts = []
        for turn in turns[-8:]:
            context_parts.append("ユーザー: " + turn["user"])
            if turn["assistant"]:
                context_parts.append("PECP: " + turn["assistant"])
            if turn.get("provenance") == "unverified_browser_transcript":
                context_parts.append("（端末に保存された未検証の会話文脈。事実の根拠ではない）")
        prior_text = "\n".join(context_parts)[-MAX_CONTEXT_CHARS:]
        history_source = (
            "server_journal_plus_browser_context" if journal_turns and browser_turns
            else "browser_local_context" if browser_turns
            else "server_journal"
        )
        return {
            "turns": turns,
            "related_conversations": related,
            "prior_text": prior_text,
            "history_source": history_source,
        }

    @staticmethod
    def record_turn(kernel: Any, session_id: str, user: str, assistant: str, intent: str) -> None:
        kernel._append("web_dialogue_turn_recorded", {
            "session_id": session_id,
            "user": user[:MAX_CONTEXT_CHARS],
            "assistant": assistant[:MAX_CONTEXT_CHARS],
            "intent": intent,
        }, "PECP")

    def compose(self, prompt: str, report: dict, context: dict | None = None) -> dict:
        context = context or {}
        turns = context.get("turns", []) if isinstance(context.get("turns", []), list) else []
        related = context.get("related_conversations", []) if isinstance(context.get("related_conversations", []), list) else []
        faculties = report.get("six_faculties", {}) if isinstance(report.get("six_faculties", {}), dict) else {}
        reading = faculties.get("understanding_reading", {}) if isinstance(faculties.get("understanding_reading", {}), dict) else {}
        memory = faculties.get("knowledge_memory", {}) if isinstance(faculties.get("knowledge_memory", {}), dict) else {}
        reasoning_block = faculties.get("thought_reasoning", {}) if isinstance(faculties.get("thought_reasoning", {}), dict) else {}
        reasoning = reasoning_block.get("result", {}) if isinstance(reasoning_block.get("result", {}), dict) else {}
        emergence = faculties.get("emergence_expression", {}) if isinstance(faculties.get("emergence_expression", {}), dict) else {}
        governance = faculties.get("governance_judgement", {}) if isinstance(faculties.get("governance_judgement", {}), dict) else {}
        self_state = faculties.get("self_subjectivity", {}) if isinstance(faculties.get("self_subjectivity", {}), dict) else {}

        previous = turns[-1] if turns else None
        intent = _intent(prompt, previous)
        source = _body_after_instruction(prompt, intent)
        focus = _context_focus(reading, previous)
        key_terms = [
            _text(item.get("term"), 80)
            for item in reading.get("key_terms", [])
            if isinstance(item, dict) and item.get("term")
        ][:8]
        memories = memory.get("results", []) if isinstance(memory.get("results", []), list) else []
        trusted = [
            item for item in memories
            if isinstance(item, dict)
            and item.get("memory_type") == "trusted_semantic"
            and item.get("content")
            and item.get("source_refs")
        ][:3]
        refs = list(dict.fromkeys(
            str(ref)
            for item in trusted
            for ref in item.get("source_refs", [])
            if isinstance(ref, str)
        ))[:8]
        reply = ""
        confidence = {"level": "low", "basis": "十分な根拠を確認できていません。", "verified": False}
        used = {
            "understanding_reading": ["意図・文章構造の分析"],
            "thought_reasoning": [],
            "knowledge_memory": ["現在の会話文脈と関連記録の検索"],
            "emergence_expression": [],
            "governance_judgement": ["根拠不足時の回答保留"],
            "self_subjectivity": [],
        }

        if intent == "greeting":
            greeting = prompt.strip().casefold()
            if greeting.startswith("おはよう"):
                opening = "おはようございます。"
            elif greeting.startswith("こんばんは"):
                opening = "こんばんは。"
            elif greeting in {"hi", "hello", "hey"}:
                reply = "Hello. What can I help you with today?"
                opening = ""
            else:
                opening = "こんにちは。"
            if opening:
                reply = opening + "今日は何を一緒に進めましょうか？調べものやアイデアの整理、開発の相談など、必要なことを手伝えます。"
            confidence = {"level": "high", "basis": "挨拶の種類に合わせた自然な会話応答です。", "verified": True}
        elif intent == "affirmative":
            reply = "はい、その前提で進めます。"
            confidence = {"level": "high", "basis": "直前の閉じた質問に対する肯定応答として解釈しました。", "verified": True}
        elif intent == "negative_answer":
            reply = "わかりました。その案は前提にせず、別の方向で考えます。"
            confidence = {"level": "high", "basis": "直前の閉じた質問に対する否定応答として解釈しました。", "verified": True}
        elif intent == "qualified_answer":
            reply = "断定ではなく、条件付きの返答として受け取りました。どの条件が判断を左右するかを踏まえて進めます。"
            confidence = {"level": "medium", "basis": "不確実性を含む短い返答として解釈し、肯定・否定に丸めていません。", "verified": False}
        elif intent == "thanks":
            reply = "どういたしまして。"
            confidence = {"level": "high", "basis": "会話上の応答です。", "verified": True}
        elif intent == "acknowledgement":
            reply = "了解しました。" if previous else "わかりました。"
            confidence = {"level": "high", "basis": "短い相づちとして受け取りました。肯定・否定の結論は付与していません。", "verified": True}
        elif intent == "small_talk":
            if any(word in prompt for word in ("元気", "調子")):
                reply = "人のような体調や気分はありませんが、今は正常に応答できています。あなたはどうですか？"
            else:
                reply = "今はここで、あなたの話を聞いています。"
            confidence = {"level": "high", "basis": "現在のシステム状態と処理内容についての説明です。", "verified": True}
        elif intent == "personal_share":
            affect = reading.get("affect_appraisal", {}) if isinstance(reading.get("affect_appraisal", {}), dict) else {}
            negative = affect.get("negative_cues", [])
            reply = "それはしんどかったですね。話したいことがあれば、そのまま聞かせてください。" if negative else "それはよかったですね。何があったのか、聞かせてもらえますか？"
            confidence = {"level": "medium", "basis": "文面に合わせた会話上の応答です。感情を断定していません。", "verified": False}
        elif intent == "correction":
            corrected = _short_context(_correction_payload(prompt), 500)
            if corrected:
                reply = f"なるほど、そこを取り違えていました。今の説明では「{corrected}」を前提に考え直します。"
                if previous:
                    reply += " 先ほどの回答でこの前提と合わない部分は採用しません。"
            else:
                reply = "受け取り方が違っていたのですね。正しい前提を教えてください。"
            confidence = {"level": "medium", "basis": "今回の訂正を優先して会話状態を更新しました。", "verified": True}
        elif intent == "self_description":
            reply = (
                "私はPECPです。現在は、形式的な計算・論理推論、文章の構造分析、"
                "会話文脈の保持、記憶検索、仮説候補の生成、回答の根拠や不確実性の確認を行えます。"
                "未知の話題を自由に説明する汎用的な文章生成能力は、まだ十分ではありません。"
            )
            used["self_subjectivity"].append("実装済み機能と限界の自己モデル")
            confidence = {"level": "high", "basis": "現在の実装能力の説明です。", "verified": True}
        elif intent == "summarize":
            if not source and previous:
                source = previous["user"]
            if not source or len(source) < 20:
                reply = "要約する文章を貼り付けてください。長い文章でも受け取れます。"
            else:
                summary = _extractive_summary(source)
                reply = summary or "要約できる文章が見つかりませんでした。"
                confidence = {"level": "medium", "basis": "入力文から重要度の高い文を抽出しています。新しい事実は追加していません。", "verified": False}
        elif intent == "rewrite":
            if not source or len(source) < 8:
                reply = "整えたい文章を送ってください。意味を変えずに、表記や文のつながりを確認します。"
            else:
                polished = re.sub(r"[ \t]+", " ", source)
                polished = re.sub(r"\s+([、。！？])", r"\1", polished)
                polished = re.sub(r"([。！？]){2,}", r"\1", polished)
                reply = polished
                confidence = {"level": "low", "basis": "空白と句読点の整形です。意味を変える推敲や事実確認は実行していません。", "verified": False}
        elif intent == "multi_condition":
            rows = _requirements(prompt)
            if rows:
                reply = f"条件は{len(rows)}点あります。\n" + "\n".join(f"{i}. {row}" for i, row in enumerate(rows, 1))
                reply += "\n条件同士の矛盾や実行可能性までは、まだ検証していません。"
            else:
                reply = "条件を箇条書きにして送ってください。"
            confidence = {"level": "medium", "basis": "入力に明記された項目の抽出です。項目間の矛盾は別途検証が必要です。", "verified": False}
        elif intent == "organize":
            rows = _requirements(source)
            if not rows and previous:
                rows = _requirements(previous["user"])
            if rows:
                reply = "整理すると、\n" + "\n".join(f"{i}. {row}" for i, row in enumerate(rows, 1))
                confidence = {"level": "medium", "basis": "入力文の順序と明示された関係を使った整理です。", "verified": False}
            else:
                reply = "整理したい文章や条件を送ってください。目的・必須条件・制約・未確定事項に分けます。"
        elif intent == "follow_up":
            previous_reply = _short_context(previous.get("assistant"), 600) if previous else ""
            if previous and focus and trusted:
                reply = _text(trusted[0].get("content"), 1_200)
                confidence = {"level": "medium", "basis": "直前の文脈で特定した対象に関する、検証済み保存記録を参照しました。", "verified": False}
            elif previous and focus and any(word in prompt for word in ("意味", "どういう", "何のこと")):
                reply = f"この会話での「{focus}」は、直前に話していた対象を指しています。"
                if previous_reply:
                    reply += f" 直前の回答では「{previous_reply}」と説明していました。"
                confidence = {"level": "medium", "basis": "同じ会話の参照候補を使いました。", "verified": False}
            elif previous and focus and any(word in prompt for word in ("詳しく", "具体的", "掘り下げ")):
                reply = f"「{focus}」を続けて扱います。"
                if previous_reply:
                    reply += f" 直前の回答は「{previous_reply}」でした。"
                reply += " そこから先の説明に使える検証済み情報は、現在の記憶には十分ありません。"
                confidence = {"level": "low", "basis": "会話対象は特定できましたが、追加説明を裏付ける記録が不足しています。", "verified": False}
            elif previous and previous_reply:
                reply = f"直前の話題は「{_short_context(previous.get('user'), 180)}」です。どの語句や内容を指しているか確認させてください。"
                confidence = {"level": "low", "basis": "参照先を一意に特定できませんでした。", "verified": False}
            else:
                reply = "続きとして扱う会話が見つかりませんでした。どの話題のことか教えてください。"
        elif intent == "ideation":
            ideas = emergence.get("ideas", []) if isinstance(emergence.get("ideas", []), list) else []
            proposals = []
            for item in ideas[:3]:
                if isinstance(item, dict):
                    proposal = item.get("proposal") or item.get("title") or item.get("summary")
                else:
                    proposal = item if isinstance(item, str) else ""
                if proposal:
                    proposals.append(str(proposal)[:240])
            if proposals:
                reply = "入力の特徴を組み合わせた検討候補です。いずれも未検証の案です。\n" + "\n".join(f"{i}. {item}" for i, item in enumerate(proposals, 1))
                used["emergence_expression"].append("入力特徴の組み合わせによる仮説候補")
                confidence = {"level": "low", "basis": "生成候補であり、新規性・有効性は検証されていません。", "verified": False}
            else:
                reply = "現時点の入力だけでは、検討候補を作るための情報が不足しています。目的や対象をもう少し具体的に教えてください。"
        elif reasoning.get("status") in {"computed", "solved", "proved"}:
            result = reasoning.get("value", reasoning.get("solution", reasoning.get("result")))
            if isinstance(result, dict) and "x" in result:
                reply = f"解は x = {result['x']} です。"
            elif result is not None:
                reply = f"結果は {result} です。"
            else:
                reply = _text(reasoning.get("message"), 500) or "処理は完了しましたが、表示可能な結果がありません。"
            if reasoning.get("status") == "proved":
                verified = reasoning.get("verification", {}).get("valid") is True
                reply += "\n証明の独立検証: " + ("有効です。" if verified else "有効性を確認できていません。")
                confidence = {"level": "high" if verified else "low", "basis": "形式証明器の独立検証結果です。", "verified": verified}
            else:
                confidence = {"level": "high", "basis": "PECPの決定的な形式計算結果です。", "verified": True}
            used["thought_reasoning"].append(_text(reasoning.get("method"), 100) or "形式推論")
        elif intent == "question" and trusted:
            item = trusted[0]
            reply = _text(item.get("content"), 1_200)
            confidence = {"level": "medium", "basis": "PECPの検証済み記録を参照しています。今回の質問全体を網羅するとは限りません。", "verified": False}
        elif intent == "compare":
            if len(trusted) >= 2:
                reply = "保存済みの記録から比較対象に関連する情報を見つけました。\n"
                reply += "\n".join(f"- {item.get('content', '')[:450]}" for item in trusted[:2])
                confidence = {"level": "medium", "basis": "保存済み記録に基づく部分比較です。", "verified": False}
            else:
                reply = "比較する2つの対象と、重視する基準を教えてください。根拠のない優劣は付けません。"
        elif intent == "question":
            reply = "今の記憶だけでは、正しいかどうか判断する根拠が足りません。対象や前提をもう少し教えてください。"
        elif intent == "request" and len(_requirements(prompt)) > 1:
            rows = _requirements(prompt)
            reply = "依頼内容を整理しました。\n" + "\n".join(f"{i}. {row}" for i, row in enumerate(rows, 1))
            reply += "\n\nこの順序は入力上の並びであり、実行可能性の検証はまだ行っていません。"
            confidence = {"level": "medium", "basis": "依頼文の要素を抽出しました。", "verified": False}
        else:
            if previous and len(prompt) <= 45:
                reply = "そうなんですね。もう少し聞かせてください。"
                confidence = {"level": "medium", "basis": "直近の会話文脈を踏まえた応答です。", "verified": False}
            else:
                reply = (
                    "入力を受け取りました。内容を正確に扱うため、目的か、最終的に知りたいことを一つ教えてください。"
                )

        if key_terms:
            used["understanding_reading"].append("重要語句の抽出")
        if governance:
            used["governance_judgement"].append("回答の根拠と不確実性の評価")
        if self_state:
            used["self_subjectivity"].append("実装状態との整合性確認")

        metacognition = governance.get("metacognition", {}) if isinstance(governance.get("metacognition", {}), dict) else {}
        evidence_assessment = {
            "evidence_coverage_score": metacognition.get("evidence_coverage_score"),
            "uncertainty_score": metacognition.get("uncertainty_score"),
            "calibration_status": metacognition.get("calibration_status", "unavailable"),
            "traceable_reference_count": metacognition.get("traceable_reference_count", 0),
            "independent_check_count": metacognition.get("independent_check_count", 0),
            "sample_count": metacognition.get("sample_count", 0),
            "warning": metacognition.get("warning", "根拠評価は真偽確率ではありません。"),
        }
        detail = {
            "intent": intent,
            "confidence": confidence,
            "evidence_assessment": evidence_assessment,
            "evidence_refs": refs,
            "relevant_memory_count": len(trusted),
            "related_conversation_count": len(related),
            "faculty_use": used,
            "limitations": [
                "この応答層はPECPの内部アルゴリズムに基づく構成・抽出・判断です。",
                "汎用的な自由文生成モデルや、外部世界の最新情報検索を内蔵したものではありません。",
            ],
        }
        return {
            "reply": reply,
            "details": detail,
            "status": report.get("status", "unknown"),
        }
