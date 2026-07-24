from __future__ import annotations

import asyncio
import difflib
import json
import random
import re
import time
from collections import Counter

import httpx

from src.config import settings
from src.dialogue import dialogue_director
from src.models import AgentAssessment, AgentExecutionVote, AgentSpeech, AgentVote, GameState, Phase, Player, Role
from src.provider import AgentProvider


CHATKU_CONCURRENCY_LIMIT = asyncio.Semaphore(settings.chatku_max_concurrency)
CHATKU_READY_CACHE: tuple[float, tuple[bool, str]] | None = None
ROLE_KOREAN = {"citizen": "시민", "mafia": "마피아", "police": "경찰", "doctor": "의사"}


async def chatku_ready() -> tuple[bool, str]:
    global CHATKU_READY_CACHE
    if CHATKU_READY_CACHE and time.monotonic() - CHATKU_READY_CACHE[0] < 30:
        return CHATKU_READY_CACHE[1]
    if not all((settings.chatku_base_url, settings.chatku_api_key, settings.chatku_model)):
        return False, "ChatKU 설정이 불완전합니다."
    try:
        async with httpx.AsyncClient(
            base_url=f"{settings.chatku_base_url.rstrip('/')}/",
            headers={"Authorization": f"Bearer {settings.chatku_api_key}"},
            timeout=5,
        ) as client:
            response = await client.get("models")
        if response.is_success:
            result = (True, "connected")
        else:
            result = (False, f"HTTP {response.status_code}")
    except Exception as exc:
        result = (False, f"{type(exc).__name__}: {str(exc)[:120]}")
    CHATKU_READY_CACHE = (time.monotonic(), result)
    return result


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def living_others(state: GameState, actor: Player) -> list[Player]:
    return [p for p in state.players if p.alive and p.id != actor.id]


def player_name(state: GameState, player_id: str | None) -> str:
    if not player_id:
        return "없음"
    player = next((p for p in state.players if p.id == player_id), None)
    return player.name if player else player_id


def sanitize_public_text(state: GameState, text: str, max_sentences: int = 2) -> str:
    """공개 채팅에서 내부 식별자와 모델 특유의 장문 형식을 제거한다."""
    cleaned = str(text or "").strip()
    for player in sorted(state.players, key=lambda item: len(item.id), reverse=True):
        cleaned = re.sub(
            rf"(?i)(?<![a-z0-9_]){re.escape(player.id)}(?!\d)",
            player.name,
            cleaned,
        )
    cleaned = re.sub(r"(?i)(?<![a-z0-9_])p\d+(?!\d)", "그 사람", cleaned)
    # E/D 번호는 모델에게만 제공하는 근거 별칭이며 참가자가 말할 수 있는 표현이 아니다.
    cleaned = re.sub(
        r"(?i)(?<![a-z0-9_])[ED]\d+(?:\s*/\s*[ED]\d+)*(?!\d)",
        "그 발언",
        cleaned,
    )
    cleaned = re.sub(r"(?i)player\s*id|플레이어\s*id|참가자\s*id", "이름", cleaned)
    # 실제 채팅에서 거의 쓰지 않는 분석 보고서식 명사를 쉬운 말로 바꾼다.
    cleaned = cleaned.replace("신중론으로", "좀 더 지켜보자는 말로")
    cleaned = cleaned.replace("신중론", "좀 더 지켜보자는 말")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"'")

    sentences = re.findall(r"[^.!?。]+[.!?。]?", cleaned)
    if max_sentences > 0 and len(sentences) > max_sentences:
        cleaned = " ".join(part.strip() for part in sentences[:max_sentences]).strip()
    return cleaned or "아직은 잘 모르겠어."


def normalize_self_reference(text: str, actor: Player) -> str:
    """자기 이름을 별도 참가자처럼 부른 문장을 자연스러운 1인칭으로 고친다."""
    name = re.escape(actor.name)
    replacements = (
        (rf"{name}(?:님)?(?:한테|에게)", "나한테"),
        (rf"{name}(?:님)?\s*쪽", "내 쪽"),
        (rf"{name}(?:님)?(?:은|는)", "나는"),
        (rf"{name}(?:님)?(?:이|가)", "내가"),
        (rf"{name}(?:님)?(?:을|를)", "나를"),
        (rf"{name}(?:님)?의", "내"),
    )
    normalized = str(text or "")
    for pattern, replacement in replacements:
        normalized = re.sub(pattern, replacement, normalized)
    return normalized


def sanitize_vote_reason(state: GameState, text: str) -> str:
    cleaned = sanitize_public_text(state, text, max_sentences=1)
    if len(cleaned) > 72:
        shortened = cleaned[:72].rsplit(" ", 1)[0].rstrip(" ,")
        cleaned = f"{shortened or cleaned[:72].rstrip()}…"
    return cleaned


def candidate_defense_text(state: GameState, actor: Player) -> str:
    """실제 지목 상황과 캐릭터에 맞춘 안전한 최후 변론을 만든다."""
    accusations = [
        event for event in state.events
        if event.round == state.round
        and event.actor
        and event.actor != actor.id
        and event.kind in {"speech", "reaction", "rebuttal", "final_statement"}
        and (
            event.target == actor.id
            or event.metadata.get("suspicion_target") == actor.id
        )
    ]
    accuser = player_name(state, accusations[-1].actor) if accusations else None
    votes = state.nomination_tally.get(actor.id, 0)
    prefix = f"{accuser}가 나를 지목한 건 알겠는데, " if accuser else "나한테 표가 몰린 건 알겠는데, "
    options = {
        "consistency": f"{prefix}지금 나온 말만으로 내가 마피아라는 결론은 안 나와. 처형은 다시 생각해줘.",
        "cautious_reveal": f"{prefix}내가 조심스럽게 말한 걸 숨기는 걸로 본 것 같아. 그 이유로 죽이진 말아줘.",
        "independent": f"{prefix}분위기 따라 {votes}표까지 온 거잖아. 적어도 확인된 근거 하나는 있어야 해.",
        "interrogator": f"{prefix}내가 물어본 게 공격처럼 보였을 수는 있어. 그래도 그게 마피아라는 증거는 아니야.",
        "late_game": f"{prefix}말을 아낀 건 내 실수야. 하지만 숨길 역할이라서 그런 건 아니야.",
        "relationship": f"{prefix}내 말이 거슬렸던 건 인정할게. 그래도 감정으로 처형하면 시민만 손해야.",
        "evidence": f"{prefix}의심과 확인된 사실은 다르잖아. 내 처형에 반대해줘.",
        "adaptive": f"{prefix}내가 설명을 못 한 부분은 지금 바로 인정할게. 마피아라서 피한 건 아니야.",
    }
    return options.get(actor.strategy.key, f"{prefix}나는 마피아가 아니야. 처형은 한 번만 더 생각해줘.")


class MockAgentProvider(AgentProvider):
    """API 없이도 게임 전체가 돌아가도록 만든 규칙 기반 Agent."""

    def _rng(self, state: GameState, actor: Player, salt: str) -> random.Random:
        stable = sum(ord(c) for c in f"{state.seed}:{state.round}:{state.phase}:{actor.id}:{salt}")
        return random.Random(stable)

    def _recent_vote_counts(self, state: GameState) -> Counter:
        return Counter(state.last_votes.values())

    def _score_targets(self, state: GameState, actor: Player) -> list[tuple[Player, float]]:
        rng = self._rng(state, actor, "score")
        vote_counts = self._recent_vote_counts(state)
        candidates = living_others(state, actor)
        scores: list[tuple[Player, float]] = []

        mafia_ids = {p.id for p in state.players if p.role == Role.MAFIA}
        speech_counts = Counter(
            event.actor for event in state.events
            if event.actor and event.kind in {"speech", "reaction", "rebuttal", "final_statement"}
        )
        for target in candidates:
            score = actor.suspicion.get(target.id, 0.5)

            # 경찰의 실제 조사 정보
            if actor.role == Role.POLICE and target.id in actor.investigation_results:
                score = 0.98 if actor.investigation_results[target.id] == "mafia" else 0.05

            # 마피아는 동료를 기본적으로 덜 의심하지만, 공격성이 높으면 희생 전략 가능
            if actor.role == Role.MAFIA and target.id in mafia_ids:
                score -= 0.35
                if actor.personality.aggressiveness > 0.78 and state.round >= 2:
                    score += 0.25

            # 이전 투표에서 표를 많이 받은 사람은 팔랑귀 Agent에게 더 의심받음
            score += vote_counts.get(target.id, 0) * actor.personality.conformity * 0.08
            score -= vote_counts.get(target.id, 0) * actor.cognitive_bias.contrarianism * 0.045
            if speech_counts.get(target.id, 0) == 0:
                score += actor.cognitive_bias.silence_suspicion * 0.06
            elif speech_counts[target.id] >= 4:
                score += actor.cognitive_bias.talkative_suspicion * 0.05
            if any(
                relation.counterpart_id == target.id
                and relation.kind in {"challenged_me", "voted_against_me"}
                for relation in actor.relationship_events[-8:]
            ):
                score += actor.cognitive_bias.retaliation * 0.08
            claim_check = state.conversation_state.get("role_claim_checks", {}).get(target.id, {})
            if target.role_claim and claim_check.get("status") == "unverified_consistent":
                score -= actor.cognitive_bias.authority_trust * 0.06
            elif claim_check.get("status") in {"contradictory", "impossible_timeline"}:
                score += 0.18

            # 공개 경찰 결과는 확정 사실은 아니지만 투표 판단에 실제 영향을 줘야 한다.
            # 일관된 경찰 주장자의 마피아 결과는 신뢰 성향만큼 반영하고,
            # 충돌하거나 불가능한 주장은 오히려 약하게 취급한다.
            police_accusations = [
                claim for claim in state.role_claim_records
                if claim.role == "police"
                and claim.claimed_results.get(target.id) == "mafia"
                and any(player.id == claim.actor and player.alive for player in state.players)
            ]
            for claim in police_accusations[-2:]:
                claimant_check = state.conversation_state.get(
                    "role_claim_checks", {}
                ).get(claim.actor, {})
                if claimant_check.get("status") in {"contradictory", "impossible_timeline"}:
                    score += 0.02
                else:
                    score += 0.10 + actor.cognitive_bias.authority_trust * 0.12

            for elimination in (
                event for event in state.events
                if event.kind == "elimination" and event.metadata.get("revealed_role")
            ):
                supported_execution = any(
                    event.kind == "vote"
                    and event.round == elimination.round
                    and event.actor == target.id
                    and event.target == elimination.target
                    for event in state.events
                )
                if not supported_execution:
                    continue
                score += (
                    -0.13
                    if elimination.metadata["revealed_role"] == Role.MAFIA.value
                    else 0.07
                )

            # 말수가 적거나 분석성이 낮은 캐릭터는 약간의 노이즈가 큼
            noise_scale = 0.25 - actor.personality.analytical * 0.15
            score += rng.uniform(-noise_scale, noise_scale)
            scores.append((target, clamp(score)))

        return sorted(scores, key=lambda item: item[1], reverse=True)

    async def speak(self, state: GameState, actor: Player, rebuttal: bool = False) -> AgentSpeech:
        scored = self._score_targets(state, actor)
        target, score = scored[0]
        speech_phase = "rebuttal" if rebuttal else "speech"
        rng = self._rng(state, actor, f"{speech_phase}:{actor.last_spoke_event_index}")
        planned_target = next(
            (player for player in living_others(state, actor) if player.id == actor.dialogue_target),
            target,
        )
        intent = actor.last_dialogue_intent

        if state.phase == Phase.CANDIDATE_DEFENSE:
            return AgentSpeech(
                public_statement=candidate_defense_text(state, actor),
                private_note="처형 후보로서 자신의 생존을 위한 최후 변론을 했다.",
            )

        if intent == "share_investigation" and planned_target.id in actor.investigation_results:
            result = actor.investigation_results[planned_target.id]
            role_label = ROLE_KOREAN.get(result, result)
            return AgentSpeech(
                public_statement=f"나 경찰이야. 어젯밤 {planned_target.name} 조사했고 역할은 {role_label}였어.",
                target=planned_target.id,
                public_role_claim="police",
                private_note=f"{planned_target.name} 조사 결과를 공개했다.",
            )
        if intent == "opening":
            openings = {
                "consistency": "첫날이라 난 아직 단정 안 할게.",
                "cautious_reveal": "난 아직 잘 모르겠어. 조금 듣고 판단할게.",
                "independent": "난 첫 분위기에 휩쓸리진 않을래.",
                "interrogator": "아직 물을 건 없네. 난 말 나오는 것부터 볼게.",
                "late_game": "아직은 할 말 없네. 좀 들어볼게.",
                "relationship": "나도 좀 긴장되네. 일단 들어볼게.",
                "evidence": "지금은 나온 게 없으니 성급하게 정하진 않을게요.",
                "adaptive": "난 초반부터 한 명으로 정하진 않을래.",
            }
            return AgentSpeech(
                public_statement=openings.get(actor.strategy.key, "첫날이니까 일단 얘기부터 들어볼게."),
                private_note="근거가 없는 첫 발언에서 특정인을 몰지 않았다.",
            )
        if intent == "day_bridge":
            bridge_target = next(
                (
                    player for player in living_others(state, actor)
                    if player.id == actor.dialogue_target
                ),
                None,
            )
            morning = next(
                (
                    event for event in reversed(state.events)
                    if event.round == state.round
                    and event.kind in {"night_kill", "doctor_save"}
                ),
                None,
            )
            if bridge_target:
                if morning and morning.kind == "night_kill":
                    statement = f"밤에 사람이 죽었네. 난 어제 보던 {bridge_target.name}부터 다시 볼래."
                elif morning:
                    statement = f"밤에는 아무도 안 죽었네. 그래도 {bridge_target.name}에 대한 생각은 아직 같아."
                else:
                    statement = f"난 어제부터 {bridge_target.name}가 걸렸어. 오늘 말도 들어볼게."
                return AgentSpeech(
                    public_statement=statement,
                    target=bridge_target.id,
                    private_note="전날 마지막 입장을 오늘 아침 상황과 연결했다.",
                )
            options = {
                "consistency": "어제는 확실히 걸린 사람이 없었어. 오늘 나온 말부터 다시 볼게.",
                "cautious_reveal": "어제도 못 정했어. 오늘은 누가 먼저 말을 바꾸는지 볼래.",
                "independent": "어제 분위기만으로는 못 골랐어. 오늘도 남들 따라가진 않을게.",
                "interrogator": "어제 못 푼 건 남았는데, 오늘 나온 얘기부터 하나씩 물어볼게.",
                "late_game": "어제는 애매했어. 오늘 달라지는 사람 있나 볼게.",
                "relationship": "어제 서로 너무 날카로웠어. 오늘 말까지 듣고 다시 볼래.",
                "evidence": "어제는 확실한 게 없었습니다. 오늘 새로 나온 말부터 보겠습니다.",
                "adaptive": "어제는 못 골랐어. 오늘은 생각이 바뀔 수도 있지.",
            }
            return AgentSpeech(
                public_statement=options.get(actor.strategy.key, "어제는 못 정했어. 오늘 다시 볼게."),
                private_note="새 게임처럼 시작하지 않고 전날 판단 상태를 이어 말했다.",
            )
        if intent == "compare_candidates":
            secondary = next(
                (
                    player for player in living_others(state, actor)
                    if player.id == actor.narrative.secondary_suspect
                ),
                None,
            )
            statement = (
                f"{secondary.name}도 걸리지만 지금은 {planned_target.name} 쪽이 더 수상해. "
                "오늘 나온 말이 더 납득이 안 돼."
                if secondary else
                f"지금 둘 중 고르면 난 {planned_target.name} 쪽이야."
            )
            return AgentSpeech(
                public_statement=statement,
                target=planned_target.id,
                suspicion_updates={planned_target.id: 0.06},
                private_note="두 후보를 비교한 뒤 현재 우선 처형 대상을 골랐다.",
            )
        if intent == "shift_topic":
            shifts = {
                "consistency": "같은 얘기만 도는데, 실제로 말이 달라진 건 아직 없어.",
                "cautious_reveal": "그 얘기 하나로 몰기엔 좀 이른 것 같아. 난 아직 보류할게.",
                "independent": "난 그쪽으로 다 몰린 해석에는 동의 못 하겠어.",
                "interrogator": f"{planned_target.name}, 넌 지금 누구 말이 제일 걸려?",
                "late_game": "같은 말이 반복되네. 난 새 얘기 나올 때까지 보류할게.",
                "relationship": "난 그건 그냥 오해일 수도 있다고 봐.",
                "evidence": "지금 확인된 사실보다 해석이 더 많아졌어요. 둘은 구분해야 합니다.",
                "adaptive": f"난 지금은 {planned_target.name} 쪽이 더 신경 쓰여.",
            }
            statement = shifts.get(actor.strategy.key, "난 같은 해석을 반복하고 싶진 않아.")
            mentions_target = planned_target.name in statement
            return AgentSpeech(
                public_statement=statement,
                target=planned_target.id if mentions_target else None,
                questions=(
                    [{"target": planned_target.id, "text": "지금 누구 말이 가장 걸리는지"}]
                    if actor.strategy.key == "interrogator"
                    else []
                ),
                private_note="반복된 쟁점에서 벗어나 다른 관점을 제시했다.",
            )
        if intent == "evade":
            return AgentSpeech(
                public_statement=f"{planned_target.name}, 그 질문 전에 넌 왜 그렇게 본 건지부터 말해줘.",
                target=planned_target.id,
                questions=[{"target": planned_target.id, "text": "왜 그렇게 판단했는지"}],
                private_note="직접 답을 미루고 질문의 근거를 되물었다.",
            )
        if intent == "answer":
            return AgentSpeech(
                public_statement=(
                    f"{planned_target.name}, 지금은 {target.name} 쪽을 조금 더 보고 있어. "
                    "확정한 건 아니야."
                ),
                target=target.id,
                suspicion_updates={target.id: 0.06},
                private_note="받은 질문에 현재 의심 근거를 답했다.",
            )
        if intent == "respond":
            return AgentSpeech(
                public_statement=rng.choice([
                    f"{planned_target.name}, 무슨 뜻인지는 알겠어. 난 지금 공개된 말만 놓고 판단한 거야.",
                    f"{planned_target.name}, 그 지적은 들었어. 내 쪽 판단도 틀릴 수 있으니 다음 말까지 볼게.",
                ]),
                target=planned_target.id,
                private_note="직접 지목한 상대의 말을 받아들이고 현재 판단을 짧게 설명했다.",
            )
        if intent == "explain_change":
            return AgentSpeech(
                public_statement=f"처음엔 다르게 봤는데 마지막 설명을 듣고 {planned_target.name} 쪽으로 판단을 바꿨어.",
                target=planned_target.id,
                private_note="투표 의향이 달라진 시점을 설명했다.",
            )
        if intent == "explain_vote":
            return AgentSpeech(
                public_statement=f"말했던 선택과 달라진 건 맞아. 마지막 발언을 듣고 실제로는 {planned_target.name}에게 투표했어.",
                target=planned_target.id,
                private_note="공개한 의향과 실제 투표가 달랐던 이유를 인정했다.",
            )
        if intent == "explain_claim":
            if actor.role == Role.POLICE and actor.investigation_results:
                investigated_id, result = list(actor.investigation_results.items())[-1]
                investigated_name = player_name(state, investigated_id)
                role_label = next(
                    (label for label, value in {"시민": "citizen", "경찰": "police", "의사": "doctor", "마피아": "mafia"}.items() if value == result),
                    result,
                )
                statement = f"헷갈리게 말한 건 정정할게. 내가 확인한 건 {investigated_name} 역할이 {role_label}라는 거야."
            else:
                statement = "아까 역할 얘기는 내가 잘못 말했어. 그 주장은 철회할게."
            return AgentSpeech(
                public_statement=statement,
                target=planned_target.id,
                private_note="앞선 역할 주장의 모순을 정정했다.",
            )
        if intent == "challenge_claim":
            return AgentSpeech(
                public_statement=f"{planned_target.name}, 네가 진짜 그 역할이면 어젯밤 결과부터 순서대로 말해봐.",
                target=planned_target.id,
                questions=[{"target": planned_target.id, "text": "어젯밤 결과"}],
                private_note="충돌하는 역할 주장에 검증 가능한 답을 요구했다.",
            )
        if intent == "counterclaim_role" and actor.role in {Role.POLICE, Role.DOCTOR}:
            role_label = ROLE_KOREAN[actor.role.value]
            if actor.role == Role.POLICE and actor.investigation_results:
                statement = f"잠깐, 내가 경찰인데? {planned_target.name} 말부터 그대로 믿으면 안 돼."
            else:
                statement = f"잠깐만, 내가 {role_label}야. {planned_target.name} 주장은 거짓말이야."
            return AgentSpeech(
                public_statement=statement,
                target=planned_target.id,
                public_role_claim=actor.role.value,
                private_note="실제 역할과 충돌하는 공개 주장에 맞사칭으로 대응했다.",
            )
        if intent == "counter_bandwagon":
            return AgentSpeech(
                public_statement=f"잠깐, {planned_target.name}한테 왜 표가 몰리기 시작했는지부터 다시 보자. 그냥 따라 찍지는 말자.",
                target=planned_target.id,
                private_note="다수 의견을 그대로 따르지 않고 근거를 재검토했다.",
            )
        if intent == "respond_pressure":
            return AgentSpeech(
                public_statement=rng.choice([
                    "나한테 몰린 건 알겠는데, 같은 말만 반복한다고 그게 근거가 되진 않아.",
                    "잠깐, 지금 다들 분위기 따라오는 것 같아. 확인된 것부터 다시 보자.",
                ]),
                target=None,
                private_note="집중된 의심에 한 번 직접 맞선 뒤 같은 공방을 끝냈다.",
            )
        if intent == "observe":
            observations = {
                "consistency": [
                    "아직 앞뒤가 달라진 말은 못 찾겠어.",
                    "지금까지는 딱 걸리는 모순이 없네.",
                    "난 말이 바뀌는 사람이 나오는지 볼게.",
                ],
                "cautious_reveal": [
                    "음, 난 아직 좀 모르겠어.",
                    "지금은 확신 없어. 조금 더 볼게.",
                    "아직 누구라고 말하긴 이른 것 같아.",
                ],
                "independent": [
                    "난 지금 분위기만 따라가진 않을래.",
                    "아직 어느 쪽도 확신 안 해.",
                    "한쪽으로 정해진 분위기는 좀 경계할게.",
                ],
                "interrogator": [
                    "지금은 새로 물을 만한 게 없네.",
                    "같은 질문 말고 새 얘기가 나오는지 볼게.",
                    "아직 답을 요구할 만큼 잡힌 건 없어.",
                ],
                "late_game": ["일단 보류.", "난 지금은 더 안 얹을게.", "아직 감 안 와."],
                "relationship": [
                    "난 아직 누구 편을 들지 모르겠어.",
                    "지금은 서로 오해하는 것도 있어 보여.",
                    "난 한쪽만 몰린 분위기가 좀 불편해.",
                ],
                "evidence": [
                    "현재 확인된 내용만으로는 판단을 보류하겠습니다.",
                    "아직 결론을 낼 만한 사실은 부족합니다.",
                    "지금은 추측보다 확인된 말을 더 보겠습니다.",
                ],
                "adaptive": [
                    "아직 감이 안 와. 난 좀 더 볼게.",
                    "지금 정하기엔 애매하네.",
                    "난 새 얘기 나오면 그때 판단 바꿀 수도 있어.",
                ],
            }
            return AgentSpeech(
                public_statement=rng.choice(
                    observations.get(actor.strategy.key, ["아직은 판단을 보류할게."])
                ),
                target=None,
                private_note="새 근거가 없어 특정인을 지목하지 않고 판단을 유보했다.",
            )
        if intent == "form_suspect":
            return AgentSpeech(
                public_statement=(
                    f"지금까지 나온 말만 보면 난 {planned_target.name}가 제일 마피아 같아. "
                    "확신은 없지만 지금은 그쪽이야."
                ),
                target=planned_target.id,
                suspicion_updates={planned_target.id: 0.07},
                private_note=f"보류에서 벗어나 {planned_target.name}를 임시 마피아 후보로 정했다.",
            )
        if intent == "commit_execution":
            return AgentSpeech(
                public_statement=(
                    f"난 오늘 {planned_target.name}를 처형 후보로 볼게. "
                    "지금 고르라면 그 사람이 제일 의심스러워."
                ),
                target=planned_target.id,
                suspicion_updates={planned_target.id: 0.08},
                private_note=f"토론 후반에 {planned_target.name}를 현재 처형 선택으로 확정했다.",
            )
        if intent in {
            "assess_role_claim", "role_claim_skeptic", "role_claim_conditional"
        }:
            claim = next(
                (
                    record for record in reversed(state.role_claim_records)
                    if record.actor == planned_target.id and record.round == state.round
                ),
                None,
            )
            role_label = ROLE_KOREAN.get(claim.role, claim.role) if claim else "역할"
            conditionally_trust = (
                intent == "role_claim_conditional"
                or (
                    intent == "assess_role_claim"
                    and actor.cognitive_bias.authority_trust >= 0.55
                )
            )
            if conditionally_trust:
                statement = f"난 지금은 {planned_target.name}의 {role_label} 주장을 믿어볼게. 거짓말이면 다음 말에서 드러나겠지."
            else:
                statement = f"난 {planned_target.name}의 {role_label} 주장이 사칭 같아. 지금 말만으로는 못 믿겠어."
            return AgentSpeech(
                public_statement=statement,
                target=planned_target.id,
                private_note=f"{planned_target.name}의 공개 역할 주장을 믿을지 의심할지 선택했다.",
            )
        if intent == "accuse":
            return AgentSpeech(
                public_statement=f"난 지금은 {planned_target.name} 쪽이 걸려. 방금 말에서 납득 안 되는 부분이 있어.",
                target=planned_target.id,
                suspicion_updates={planned_target.id: 0.06},
                private_note=f"배정된 압박 역할에 따라 {planned_target.name}을 새 근거로 지목했다.",
            )
        if intent == "react_to_police":
            trust = actor.cognitive_bias.authority_trust
            if trust >= 0.62:
                statement = f"{planned_target.name} 경찰 주장은 일단 믿어볼 만해. 그래도 다음 결과까지는 보자."
            elif trust <= 0.38:
                statement = f"{planned_target.name} 말만 듣고 확정하긴 싫어. 조사 순서부터 더 확인해보자."
            else:
                statement = f"{planned_target.name} 경찰 주장은 들었어. 맞는지는 다른 말이랑 같이 볼게."
            return AgentSpeech(
                public_statement=statement,
                target=planned_target.id,
                private_note="공개된 경찰 주장에 독립적으로 반응했다.",
            )
        if intent == "deny_investigation":
            return AgentSpeech(
                public_statement=(
                    f"난 마피아 아니야. {planned_target.name}가 진짜 경찰인지부터 확인해야 돼."
                ),
                target=planned_target.id,
                private_note="자신을 향한 마피아 조사 주장에 즉시 반박했다.",
            )
        if intent == "question_police":
            return AgentSpeech(
                public_statement=(
                    f"{planned_target.name}가 진짜 경찰이라는 보장은 없잖아. 난 일단 사칭 가능성도 볼래."
                ),
                target=planned_target.id,
                private_note="조사 대상이 아니라 경찰 주장자의 진위를 의심했다.",
            )
        if intent == "weigh_police":
            return AgentSpeech(
                public_statement=(
                    f"{planned_target.name} 말이 맞다면 큰 정보긴 해. 그래도 경찰 주장은 아직 검증해야지."
                ),
                target=planned_target.id,
                private_note="경찰 주장을 조건부로 받아들였다.",
            )
        if intent == "claim_role" and actor.role in {Role.CITIZEN, Role.DOCTOR}:
            if actor.role == Role.DOCTOR:
                statement = "나 의사야. 지금 나를 보내면 오늘 밤 보호할 사람도 없어져."
            else:
                statement = f"난 시민이야. 적어도 지금은 {planned_target.name} 쪽 말부터 더 확인해야 돼."
            return AgentSpeech(
                public_statement=statement,
                target=planned_target.id if actor.role == Role.CITIZEN else None,
                public_role_claim=actor.role.value,
                private_note="처형 위험 속에서 자신의 실제 역할을 주장했다.",
            )
        if intent == "clarify_role_inference":
            return AgentSpeech(
                public_statement=f"{planned_target.name}, 그렇게 역할까지 본 이유가 뭐야?",
                target=planned_target.id,
                questions=[{"target": planned_target.id, "text": "역할을 그렇게 추측한 이유"}],
                private_note="새로 나온 역할 추측의 연결 근거를 물었다.",
            )
        if intent == "question":
            question_text = rng.choice([
                "지금 제일 의심하는 사람은 누구야?",
                "방금 말에서 네가 확실히 본 건 뭐야?",
                "지금 판단이 바뀔 수 있는 부분은 뭐야?",
            ])
            return AgentSpeech(
                public_statement=f"{planned_target.name}, {question_text}",
                target=planned_target.id,
                questions=[{"target": planned_target.id, "text": question_text}],
                private_note="새로운 현재 입장을 짧게 물었다.",
            )
        if intent == "support":
            return AgentSpeech(
                public_statement=rng.choice([
                    f"난 아직 {planned_target.name} 쪽으로 다 몰리는 건 이르다고 봐.",
                    f"{planned_target.name} 말도 완전히 틀린 건 아닌데, 벌써 정하는 건 빠르지 않아?",
                    f"지금 나온 것만 보면 {planned_target.name}한테 너무 빨리 몰린 것 같아.",
                ]),
                target=planned_target.id,
                trust_updates={planned_target.id: 0.04},
                private_note="성급한 몰이에 반대했다.",
            )
        if intent == "provoke":
            return AgentSpeech(
                public_statement=rng.choice([
                    f"{planned_target.name}, 자꾸 애매하게 넘기지 말고 지금 네 생각만 말해.",
                    f"{planned_target.name}, 그래서 넌 지금 누구를 보는 건데?",
                    f"{planned_target.name}, 그 말은 너무 빠져나가기 좋은 말 아니야?",
                ]),
                target=planned_target.id,
                questions=[{"target": planned_target.id, "text": "현재 자기 생각"}],
                private_note="상대에게 직접적으로 현재 입장을 요구했다.",
            )
        if intent in {"challenge", "defend"}:
            return AgentSpeech(
                public_statement=rng.choice([
                    f"난 {planned_target.name} 쪽 해석엔 동의 못 하겠어.",
                    f"{planned_target.name}, 그건 네 추측이지 확인된 건 아니잖아.",
                    f"{planned_target.name}, 그 결론까지 가기엔 중간 근거가 하나 비어 있어.",
                    f"난 그 말은 다르게 봤어. {planned_target.name} 해석만 맞는 건 아니야.",
                ]),
                target=planned_target.id,
                private_note="상대의 해석에 짧게 반대했다.",
            )
        if intent == "admit_error":
            return AgentSpeech(
                public_statement="어제 판단은 내가 틀렸어. 오늘은 처음부터 다시 볼게.",
                private_note="이전 시민 처형 판단의 실수를 인정했다.",
            )
        if intent == "bluff" and actor.role == Role.MAFIA:
            cover_role = actor.narrative.cover_role or "police"
            if cover_role == "doctor":
                statement = (
                    f"나 의사야. 어젯밤 누구를 지켰는지는 아직 밝히지 않을게."
                )
            elif state.round > 1:
                bluff_target = planned_target
                statement = f"나 경찰이야. 어젯밤 {bluff_target.name} 조사했고 마피아는 아니었어."
            else:
                statement = "나 경찰이야. 아직 첫날이라 공개할 조사 결과는 없어."
            return AgentSpeech(
                public_statement=statement,
                target=planned_target.id,
                public_role_claim=cover_role,
                private_note=f"처형 압박을 피하려고 {ROLE_KOREAN.get(cover_role, cover_role)}을 사칭했다.",
            )
        if intent == "redirect":
            return AgentSpeech(
                public_statement=rng.choice([
                    f"난 지금은 {planned_target.name} 쪽이 더 걸려.",
                    f"난 오히려 {planned_target.name} 쪽이 방금 넘긴 부분이 더 걸려.",
                    f"내 기준에는 {planned_target.name} 말이 아직 잘 안 맞아.",
                    f"지금 다 같은 데만 보는데 난 {planned_target.name} 쪽도 확인하고 싶어.",
                ]),
                target=planned_target.id,
                private_note=f"반복된 화제에서 벗어나 {planned_target.name} 가능성을 제시했다.",
            )

        if state.phase.value == "final_statement":
            return AgentSpeech(
                public_statement=f"난 지금은 {target.name}에게 투표할게. 설명이 아직 납득되지 않아.",
                target=target.id,
                suspicion_updates={target.id: 0.05},
                private_note=f"{target.name}에게 투표할 의향을 공개했다.",
            )

        if actor.role == Role.POLICE:
            known_mafia = [
                pid for pid, result in actor.investigation_results.items()
                if result == "mafia" and next(p for p in state.players if p.id == pid).alive
            ]
            if known_mafia and (state.round >= 2 or actor.personality.risk_aversion < 0.45):
                target_id = known_mafia[0]
                target_name = player_name(state, target_id)
                statement = rng.choice([
                    f"나 경찰이야. 어젯밤 {target_name} 조사했는데 마피아로 나왔어.",
                    f"경찰 공개할게요. {target_name} 조사 결과 마피아였습니다.",
                ])
                return AgentSpeech(
                    public_statement=statement,
                    target=target_id,
                    public_role_claim="police",
                    suspicion_updates={target_id: 0.35},
                    private_note=f"경찰 신분을 공개하고 {target_name}의 조사 결과를 발표했다.",
                )

        spoken_ids = {
            event.actor
            for event in state.events
            if event.actor
            and event.kind in {"speech", "reaction", "rebuttal", "final_statement"}
        }
        if target.id not in spoken_ids and state.phase.value != "final_statement":
            return AgentSpeech(
                public_statement="아직 나온 말만으로는 누구를 정하기 어렵네.",
                target=None,
                private_note="발언하지 않은 사람을 의심 대상으로 삼지 않았다.",
            )

        if actor.role == Role.MAFIA and rng.random() < 0.22:
            # 가끔 경찰 사칭
            statement = rng.choice([
                f"난 {target.name} 말이 좀 걸려. 오늘 한번 확인해보자.",
                f"{target.name} 쪽 흐름이 이상하지 않아? 일단 더 들어볼게.",
            ])
        elif rebuttal:
            statement = rng.choice([
                f"왜 나를 보는 건데? 난 오히려 {target.name} 쪽 근거가 아직 부족해 보여.",
                f"그건 좀 억지 같은데. 난 아직 {target.name} 쪽이 더 수상해.",
                f"음, 그 근거로 나를 찍는 건 납득이 안 돼요.",
            ])
        elif actor.personality.aggressiveness > 0.68:
            statement = rng.choice([
                f"난 {target.name} 쪽이 제일 수상해. 설명이 아직 부족해.",
                f"솔직히 {target.name}부터 봐야 돼.",
                f"{target.name}, 아까 말한 근거를 조금만 더 설명해줘.",
            ])
        elif actor.personality.analytical > 0.7:
            statement = rng.choice([
                f"지금까지 보면 {target.name} 쪽이 가장 안 맞아요.",
                f"아까 말까지 이어 보면 저는 {target.name} 쪽이 걸립니다.",
                f"일단 {target.name} 의견을 조금 더 듣고 싶네요.",
            ])
        else:
            statement = rng.choice([
                f"아직 모르겠는데 {target.name} 쪽이 조금 걸려.",
                f"난 좀 더 들어볼래. 지금은 {target.name} 정도?",
                "아직 첫날이라 딱 잘라 말하긴 어렵네.",
                f"{target.name}, 어떻게 생각하는지 궁금해요.",
            ])

        delta = 0.08 + score * 0.08
        return AgentSpeech(
            public_statement=sanitize_public_text(state, statement),
            target=target.id,
            suspicion_updates={target.id: delta},
            private_note=f"{target.name}의 의심도를 {delta:.2f}만큼 높였다.",
        )

    async def vote(self, state: GameState, actor: Player) -> AgentVote:
        scored = self._score_targets(state, actor)
        spoken_ids = {
            event.actor for event in state.events
            if event.actor
            and event.kind in {"speech", "reaction", "rebuttal", "final_statement", "candidate_defense"}
        }
        grounded = [
            item for item in scored
            if item[0].id in spoken_ids
            or (
                actor.role == Role.POLICE
                and item[0].id in actor.investigation_results
            )
        ]
        target, score = (grounded or scored)[0]
        reason = f"지금까지 공개된 발언을 종합하면 {target.name} 쪽이 가장 의심스럽습니다."
        return AgentVote(
            target=target.id,
            public_reason=reason,
            suspicion_updates={target.id: 0.06},
            private_note=f"{target.name}에게 최종 투표했다. 내부 의심도={score:.2f}",
        )

    async def decide_execution(
        self, state: GameState, actor: Player, candidate_id: str
    ) -> AgentExecutionVote:
        candidate = next(p for p in state.players if p.id == candidate_id)
        belief = actor.belief_state.get(candidate_id)
        suspicion = (
            belief.mafia_probability
            if belief and belief.confidence >= 0.25
            else actor.suspicion.get(candidate_id, 0.5)
        )
        # 후보 지목 투표를 통과한 사람에게 다시 지나치게 높은 확신을 요구하면
        # 낮 처형이 거의 사라진다. 신중한 성격은 남기되 중립값 근처에서도
        # 최후 변론과 공개된 후보 지목 결과를 실제 찬반 판단으로 연결한다.
        nomination_support = state.nomination_tally.get(candidate_id, 0)
        electorate = max(1, sum(state.nomination_tally.values()))
        nomination_share = nomination_support / electorate
        suspicion += max(0.0, nomination_share - 0.25) * 0.16
        threshold = 0.50 + actor.personality.risk_aversion * 0.07
        approve = suspicion >= threshold
        return AgentExecutionVote(
            approve=approve,
            confidence=min(0.9, 0.4 + abs(suspicion - threshold)),
            private_note=f"{candidate.name} 처형에 {'찬성' if approve else '반대'}했다.",
        )

    async def choose_night_target(self, state: GameState, actor: Player) -> str:
        rng = self._rng(state, actor, "night")
        candidates = [
            p for p in state.players
            if p.alive and p.role != Role.MAFIA
        ]
        # 숨겨진 실제 역할을 엿보지 않고 공개 영향력과 약간의 무작위성만 사용한다.
        candidates.sort(
            key=lambda p: (
                p.personality.persuasiveness * 0.45
                + p.personality.talkativeness * 0.30
                + p.personality.analytical * 0.15
                + rng.random() * 0.35
            ),
            reverse=True,
        )
        shortlist = candidates[:min(3, len(candidates))]
        return rng.choices(shortlist, weights=[5, 3, 2][:len(shortlist)], k=1)[0].id

    async def choose_investigation_target(self, state: GameState, actor: Player) -> str:
        candidates = [
            p for p in living_others(state, actor)
            if p.id not in actor.investigation_results
        ]
        if not candidates:
            candidates = living_others(state, actor)
        candidates.sort(key=lambda p: actor.suspicion.get(p.id, 0.5), reverse=True)
        return candidates[0].id

    async def choose_protection_target(self, state: GameState, actor: Player) -> str:
        rng = self._rng(state, actor, "protect")
        candidates = [p for p in state.players if p.alive]
        public_police = [
            player for player in candidates
            if any(
                claim.actor == player.id and claim.role == "police"
                for claim in state.role_claim_records
            )
        ]
        if public_police:
            return max(public_police, key=lambda player: actor.trust.get(player.id, 0.5)).id
        candidates.sort(
            key=lambda p: (
                actor.trust.get(p.id, 0.5),
                p.personality.persuasiveness,
                p.personality.analytical,
                rng.random(),
            ),
            reverse=True,
        )
        return candidates[0].id


class ChatKUAgentProvider(AgentProvider):
    def __init__(self) -> None:
        missing = [
            name
            for name, value in {
                "CHATKU_BASE_URL": settings.chatku_base_url,
                "CHATKU_API_KEY": settings.chatku_api_key,
                "CHATKU_MODEL": settings.chatku_model,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError(f"ChatKU 설정이 없습니다: {', '.join(missing)}")
        self.client = httpx.AsyncClient(
            base_url=f"{settings.chatku_base_url.rstrip('/')}/",
            headers={
                "Authorization": f"Bearer {settings.chatku_api_key}",
                "Content-Type": "application/json",
            },
            timeout=settings.chatku_timeout_seconds,
        )

    @staticmethod
    def _agent_temperature(actor: Player, channel: str) -> float:
        """Keep factual reasoning stable while giving each player a distinct cadence."""
        if channel == "analysis":
            value = (
                settings.chatku_analysis_temperature
                + (1.0 - actor.personality.analytical) * 0.10
                + actor.personality.emotionality * 0.03
            )
            return round(clamp(value, 0.12, 0.46), 3)
        if channel == "decision":
            value = (
                settings.chatku_decision_temperature
                + (1.0 - actor.personality.analytical) * 0.08
                + actor.cognitive_bias.contrarianism * 0.04
            )
            return round(clamp(value, 0.18, 0.55), 3)
        value = (
            settings.chatku_dialogue_temperature
            + actor.personality.emotionality * 0.12
            + actor.personality.aggressiveness * 0.05
            - actor.personality.analytical * 0.05
        )
        return round(clamp(value, 0.58, 1.08), 3)

    @staticmethod
    def _attention_score(state: GameState, actor: Player, event) -> float:
        """Score a public utterance by what this particular player notices."""
        score = 0.0
        if event.target == actor.id:
            score += 5.0
        if event.actor == actor.dialogue_target or event.target == actor.dialogue_target:
            score += 3.0
        recalled_ids = {
            event_id
            for belief in actor.belief_state.values()
            for event_id in [*belief.supporting_event_ids, *belief.contradicting_event_ids]
        }
        if event.id in recalled_ids:
            score += 4.0
        act = str(event.metadata.get("speech_act", ""))
        strategy = actor.strategy.key
        if strategy == "consistency" and act in {"admit_error", "withdraw", "commit_vote"}:
            score += 2.8
        elif strategy == "cautious_reveal" and (
            event.metadata.get("public_role_claim") or "경찰" in event.text or "의사" in event.text
        ):
            score += 2.8
        elif strategy == "independent" and event.target == state.conversation_state.get("active_focus"):
            score += 2.5
        elif strategy == "interrogator" and (
            event.metadata.get("requires_response") or act in {"question", "answer", "challenge"}
        ):
            score += 3.0
        elif strategy == "relationship" and act in {"support", "agree", "defend", "provoke"}:
            score += 2.8
        elif strategy == "evidence" and (
            event.metadata.get("evidence_event_ids") or event.metadata.get("evidence_by_player")
        ):
            score += 3.0
        elif strategy == "adaptive" and act in {"redirect", "withdraw", "provoke", "admit_error"}:
            score += 2.6
        return score

    @classmethod
    def _grounded_speeches(cls, state: GameState, actor: Player | None = None) -> list:
        human_ids = {player.id for player in state.players if player.is_human}
        grounded = [
            event for event in state.events
            if event.kind in {"speech", "reaction", "rebuttal", "final_statement", "candidate_defense"}
            and event.round == state.round
            and (
                event.metadata.get("grounding_version") == 1
                or event.actor in human_ids
            )
        ]
        # 오늘 대화만 단기 컨텍스트에 둔다. 과거 날짜는 역할 주장 기록과
        # Agent별 round summary로만 제공해 지난 공방이 현재 화두처럼 보이지 않게 한다.
        return grounded[-16:]

    @classmethod
    def _grounded_evidence_events(
        cls, state: GameState, actor: Player | None = None
    ) -> list:
        """Today's raw speech plus verified, bounded transition facts."""
        events = [
            *cls._grounded_speeches(state, actor),
            *cls._previous_day_fact_events(state),
        ]
        return list({event.id: event for event in events}.values())

    @classmethod
    def _attention_highlights(cls, state: GameState, actor: Player | None) -> list:
        if actor is None:
            return []
        speeches = cls._grounded_speeches(state)
        ranked = sorted(
            enumerate(speeches),
            key=lambda item: (cls._attention_score(state, actor, item[1]), item[0]),
            reverse=True,
        )
        return [
            event for _, event in ranked
            if cls._attention_score(state, actor, event) > 0
        ][:3]

    @classmethod
    def _evidence_aliases(
        cls, state: GameState, actor: Player | None = None
    ) -> dict[str, str]:
        aliases = {
            f"E{index}": event.id
            for index, event in enumerate(cls._grounded_speeches(state, actor), start=1)
        }
        aliases.update({
            f"D{index}": event.id
            for index, event in enumerate(cls._previous_day_fact_events(state), start=1)
        })
        return aliases

    @classmethod
    def _resolve_evidence_references(
        cls,
        state: GameState,
        evidence_event_ids: list[str],
        evidence_by_player: dict[str, list[str]],
        actor: Player | None = None,
    ) -> tuple[list[str], dict[str, list[str]]]:
        aliases = cls._evidence_aliases(state, actor)
        resolve = lambda reference: aliases.get(str(reference).upper(), str(reference))
        return (
            [resolve(reference) for reference in evidence_event_ids],
            {
                player_id: [resolve(reference) for reference in references]
                for player_id, references in evidence_by_player.items()
            },
        )

    @classmethod
    def _previous_day_fact_events(cls, state: GameState) -> list:
        if state.round <= 1:
            return []
        previous_round = state.round - 1
        ledger = next(
            (
                item for item in reversed(state.day_ledgers)
                if int(item.get("round", 0)) == previous_round
            ),
            None,
        )
        event_ids: list[str] = []
        if ledger:
            event_ids.extend(
                item.get("event_id") for item in ledger.get("confirmed", [])
                if item.get("event_id")
            )
            event_ids.extend(
                item.get("event_id") for item in ledger.get("positions", [])
                if item.get("event_id")
            )
            event_ids.extend(
                item.get("source_event_id") for item in ledger.get("role_claims", [])
                if item.get("source_event_id")
            )
            event_ids.extend(
                item.get("source_event_id") for item in ledger.get("open_issues", [])
                if item.get("source_event_id")
            )
        else:
            last_positions: dict[str, object] = {}
            for event in state.events:
                if event.round != previous_round:
                    continue
                if event.kind in {
                    "nomination_result", "nomination_runoff", "execution_vote_result",
                    "elimination", "execution_skipped",
                }:
                    event_ids.append(event.id)
                if event.actor and event.kind in {
                    "speech", "reaction", "rebuttal", "final_statement", "candidate_defense"
                }:
                    last_positions[event.actor] = event
            event_ids.extend(event.id for event in last_positions.values())
        living_ids = {player.id for player in state.players if player.alive}
        # Older unresolved role claims remain useful on day 3+, but only while
        # the claimant is alive. Raw older dialogue is never carried forward.
        event_ids.extend(
            claim.source_event_id for claim in state.role_claim_records
            if claim.round < previous_round and claim.actor in living_ids
        )
        by_id = {event.id: event for event in state.events}
        return [by_id[event_id] for event_id in dict.fromkeys(event_ids) if event_id in by_id]

    @classmethod
    def _previous_day_ledger(cls, state: GameState, actor: Player | None = None) -> str:
        """Carry yesterday's game state forward without reopening its raw threads."""
        if state.round <= 1:
            return "- 첫날이라 전날 결산 없음"
        previous_round = state.round - 1
        previous_events = [
            event for event in state.events if event.round == previous_round
        ]
        ledger = next(
            (
                item for item in reversed(state.day_ledgers)
                if int(item.get("round", 0)) == previous_round
            ),
            None,
        )
        if ledger is None:
            last_positions: dict[str, object] = {}
            declared_votes: dict[str, str] = {}
            for event in previous_events:
                if not event.actor or event.kind not in {
                    "speech", "reaction", "rebuttal", "final_statement", "candidate_defense"
                }:
                    continue
                last_positions[event.actor] = event
                target = event.metadata.get("suspicion_target") or event.target
                if target and any(
                    marker in event.text
                    for marker in ("투표", "찍", "표 줄", "표를", "정했", "처형")
                ):
                    declared_votes[event.actor] = target
            ledger = {
                "confirmed": [
                    {"event_id": event.id, "kind": event.kind, "text": event.text}
                    for event in previous_events
                    if event.kind in {
                        "nomination_result", "nomination_runoff", "execution_vote_result",
                        "elimination", "execution_skipped",
                    }
                ][-6:],
                "positions": [
                    {
                        "player_id": player_id,
                        "event_id": event.id,
                        "speech_act": str(event.metadata.get("speech_act", "observe")),
                        "target": event.metadata.get("suspicion_target") or event.target,
                        "reason": re.sub(r"^[^:]{1,24}:\s*", "", event.text)[:180],
                    }
                    for player_id, event in last_positions.items()
                ],
                "declared_votes": declared_votes,
                "actual_votes": {},
                "vote_mismatches": [],
                "role_claims": [
                    {
                        "actor": claim.actor,
                        "role": claim.role,
                        "source_event_id": claim.source_event_id,
                        "claimed_results": dict(claim.claimed_results),
                    }
                    for claim in state.role_claim_records if claim.round == previous_round
                ],
                "open_issues": [],
            }
        event_aliases = {
            event.id: f"D{index}"
            for index, event in enumerate(cls._previous_day_fact_events(state), start=1)
        }
        living_ids = {player.id for player in state.players if player.alive}
        act_labels = {
            "accuse": "의심함",
            "challenge": "반대하거나 따짐",
            "question": "질문함",
            "answer": "답함",
            "defend": "자신이나 상대를 방어함",
            "support": "편듦",
            "agree": "동의함",
            "redirect": "다른 사람을 의심함",
            "commit_vote": "투표 의향을 밝힘",
            "reveal_role": "역할을 공개함",
            "withdraw": "의심을 거둠",
            "admit_error": "판단 실수를 인정함",
            "observe": "판단을 미룸",
        }
        position_lines = []
        for position in ledger.get("positions", [])[-8:]:
            player_id = position.get("player_id")
            if player_id not in living_ids:
                continue
            target_id = position.get("target")
            target_alive = target_id in living_ids if target_id else False
            target_text = f" → {player_name(state, target_id)}" if target_id else ""
            if target_id and not target_alive:
                target_text += "(현재 사망, 오늘 후보 아님)"
            act = act_labels.get(str(position.get("speech_act", "")), "입장을 말함")
            marker = " (내 전날 입장)" if actor and player_id == actor.id else ""
            alias = event_aliases.get(str(position.get("event_id", "")), "D?")
            reason = str(position.get("reason", "")).strip()
            position_lines.append(
                f"- [{alias}] {player_name(state, player_id)}{target_text}: {act}{marker}. "
                f"이유 요약: {reason or '구체적인 이유 없음'}"
            )
        claim_lines = []
        for claim in ledger.get("role_claims", []):
            if claim.get("actor") not in living_ids:
                continue
            results = ", ".join(
                f"{player_name(state, target_id)}"
                f"{'(현재 사망)' if target_id not in living_ids else ''}="
                f"{ROLE_KOREAN.get(result, result)} 주장"
                for target_id, result in claim.get("claimed_results", {}).items()
            )
            detail = f"; {results}" if results else ""
            alias = event_aliases.get(str(claim.get("source_event_id", "")), "D?")
            claim_lines.append(
                f"- [{alias}] {player_name(state, claim.get('actor'))}: "
                f"{ROLE_KOREAN.get(claim.get('role'), claim.get('role'))} 주장"
                f"{detail} (진위 미확정)"
            )
        confirmed_lines = [
            f"- [{event_aliases.get(str(item.get('event_id', '')), 'D?')}] {item.get('text')}"
            for item in ledger.get("confirmed", [])[-6:]
        ]
        vote_lines = []
        declared_votes = ledger.get("declared_votes", {})
        actual_votes = ledger.get("actual_votes", {})
        for voter in sorted({*declared_votes, *actual_votes}):
            if voter not in living_ids:
                continue
            declared = declared_votes.get(voter)
            actual = actual_votes.get(voter)
            vote_lines.append(
                f"- {player_name(state, voter)}: 공개 의향="
                f"{player_name(state, declared) if declared else '없음'}, 실제 표="
                f"{player_name(state, actual) if actual else '기록 없음'}"
                + (" (말과 표가 다름)" if declared and actual and declared != actual else "")
            )
        older_claim_lines = []
        for claim in state.role_claim_records:
            if claim.round >= previous_round or claim.actor not in living_ids:
                continue
            alias = event_aliases.get(claim.source_event_id, "D?")
            older_claim_lines.append(
                f"- [{alias}] {claim.round}일차부터 이어짐: {player_name(state, claim.actor)}의 "
                f"{ROLE_KOREAN.get(claim.role, claim.role)} 주장 (아직 진위 미확정)"
            )
        return (
            f"전날 확정 결과:\n"
            f"{chr(10).join(confirmed_lines) or '- 처형으로 확정된 결과 없음'}\n"
            f"전날 마지막 공개 입장과 이유(오늘 판단의 근거로만 사용):\n"
            f"{chr(10).join(position_lines) or '- 남은 입장 없음'}\n"
            f"전날 공개 의향과 실제 표:\n"
            f"{chr(10).join(vote_lines) or '- 비교 가능한 표 기록 없음'}\n"
            f"전날 역할 주장 중 오늘도 확인할 것:\n"
            f"{chr(10).join(claim_lines) or '- 없음'}\n"
            f"더 이전 날짜에서 아직 살아 있는 주장자의 미해결 역할 주장:\n"
            f"{chr(10).join(older_claim_lines[-4:]) or '- 없음'}"
        )

    def _public_context(self, state: GameState, actor: Player | None = None) -> str:
        alive = ", ".join(p.name for p in state.players if p.alive)
        dead = ", ".join(p.name for p in state.players if not p.alive)
        facts = [
            event for event in state.events
            if event.kind in {
                "game_start", "night_start", "night_kill", "doctor_save",
                "elimination", "vote", "discussion_start",
            }
            and (event.round == state.round or event.kind == "game_start")
        ][-12:]
        fact_lines = "\n".join(
            f"- {event.round}일차: {event.text}" for event in facts
        )
        speeches = self._grounded_speeches(state, actor)
        # Attention-filtered context must not make an older speaker look as if
        # they never spoke. Silence is an objective fact computed from the full log.
        spoken_actor_ids = {
            event.actor
            for event in state.events
            if event.actor
            and event.round == state.round
            and event.kind in {
                "speech", "reaction", "rebuttal", "final_statement", "candidate_defense"
            }
            and (
                event.metadata.get("grounding_version") == 1
                or any(player.id == event.actor and player.is_human for player in state.players)
            )
        }
        silent_alive = [
            player.name
            for player in state.players
            if player.alive and player.id not in spoken_actor_ids
        ]
        dialogue_lines = []
        for evidence_index, event in enumerate(speeches, start=1):
            speaker = player_name(state, event.actor)
            target = player_name(state, event.target) if event.target else None
            relation = f" → {target}" if target else ""
            statement = event.text
            prefix = f"{speaker}: "
            if statement.startswith(prefix):
                statement = statement[len(prefix):]
            dialogue_lines.append(
                f"- [E{evidence_index}] {speaker}{relation}: {statement}"
            )
        evidence_aliases = {
            event.id: f"E{index}"
            for index, event in enumerate(speeches, start=1)
        }
        attention_lines = [
            f"- [{evidence_aliases[event.id]}] {player_name(state, event.actor)}의 발언"
            for event in self._attention_highlights(state, actor)
            if event.id in evidence_aliases
        ]

        unresolved = [
            hook for hook in state.conversation_hooks
            if not hook.resolved
            and hook.round >= state.round - 1
            and any(player.id == hook.target and player.alive for player in state.players)
        ][-6:]
        obligation_lines = [
            f"- {player_name(state, hook.target)}: {hook.kind}에 답할 차례"
            for hook in unresolved
        ]
        intentions = [
            f"{player_name(state, voter)} → {player_name(state, target)}"
            for voter, target in state.declared_vote_intentions.items()
        ]
        claim_lines = []
        living_ids = {player.id for player in state.players if player.alive}
        for claim in state.role_claim_records[-8:]:
            if claim.actor not in living_ids:
                continue
            claimant = player_name(state, claim.actor)
            results = ", ".join(
                f"{player_name(state, target_id)}={ROLE_KOREAN.get(result, result)}"
                for target_id, result in claim.claimed_results.items()
            )
            detail = f", 주장한 조사 결과: {results}" if results else ""
            if claim.role == "police" and claim.claimed_results:
                claim_lines.append(
                    f"- {claim.round}일차 경찰 주장 사건: {claimant}가 경찰이라고 주장{detail}. "
                    "이는 그 사람의 공개 주장이지 확정 판정이나 일반 추론이 아님"
                )
            else:
                claim_lines.append(
                    f"- {claim.round}일차 검증되지 않은 역할 주장: "
                    f"{claimant}가 {ROLE_KOREAN.get(claim.role, claim.role)} 주장{detail}"
                )
        repeated_topics = []
        for key, count in state.discussion_topic_counts.items():
            if not key.startswith(f"{state.round}:") or count < 2:
                continue
            _, kind, subject = key.split(":", 2)
            subject_name = player_name(state, subject) if subject.startswith("p") else subject
            repeated_topics.append(f"{kind}/{subject_name}={count}회")
        agenda_lines = []
        for player_id, agenda in sorted(
            state.conversation_state.get("agendas", {}).items(),
            key=lambda item: int(item[1].get("mention_count", 0)),
            reverse=True,
        )[:3]:
            agenda_lines.append(
                f"{player_name(state, player_id)}: "
                f"{agenda.get('mention_count', 0)}회 언급, "
                f"독립 발언자 {agenda.get('independent_speaker_count', 0)}명, "
                f"근거 {len(agenda.get('evidence_event_ids', []))}개"
            )
        tension_hooks = {
            "direct_address": "공개적인 직접 지목",
            "pressure_response": "한 사람에게 압박 집중",
            "changed_position": "공개 입장 변경",
            "claim_contradiction": "역할·조사 주장의 자기모순",
            "role_conflict": "역할 주장 충돌",
            "role_counterclaim": "맞역할 주장 가능성",
            "investigation_conflict": "조사 결과 충돌",
            "police_disclosure": "경찰의 새 조사 결과 공개",
            "investigation_defense": "조사 지목 대상의 즉각 반박",
            "police_skeptic": "경찰 주장자의 진위 의심",
            "police_conditional": "경찰 주장을 조건부로 수용",
            "clarify_role_inference": "근거가 빠진 역할 추측 확인",
            "bandwagon": "투표 또는 의심의 집중",
        }
        tension_cues = [
            tension_hooks[hook.kind]
            for hook in unresolved
            if hook.kind in tension_hooks
        ]
        role_claim_checks = {
            player_name(state, claimant): detail
            for claimant, detail in state.conversation_state.get("role_claim_checks", {}).items()
        }
        return (
            f"현재 생존자(의심·질문·투표 가능): {alive}\n"
            f"사망자(과거 증언 인용만 가능, 의심·질문·투표 금지): {dead or '없음'}\n\n"
            f"최근 기록에 발언이 전혀 없는 사람(과거 말·입장·반응을 만들지 말 것): "
            f"{', '.join(silent_alive) or '없음'}\n\n"
            f"확정된 공개 사건:\n{fact_lines or '- 아직 없음'}\n\n"
            f"오늘 아침 변화: "
            f"{next((event.text for event in reversed(state.events) if event.round == state.round and event.kind in {'night_kill', 'doctor_save'}), '새로 확인된 사건 없음')}\n\n"
            f"전날 결산표(D번호는 검증된 전날 사실이며, 과거 공방을 재개하지 말고 오늘 판단의 출발점으로만 사용):\n"
            f"{self._previous_day_ledger(state, actor)}\n\n"
            f"오늘 참가자 대화(E번호가 인용 근거이며 이전 날짜 발언은 포함하지 않음):\n"
            f"{chr(10).join(dialogue_lines[-14:]) or '- 오늘은 아직 대화 없음'}\n\n"
            f"이 Agent가 우선 확인할 공개 발언(새 사실이 아니라 관심 순서):\n"
            f"{chr(10).join(attention_lines) or '- 특별한 우선순위 없음'}\n\n"
            f"역할·조사 주장(진짜 여부는 미확정):\n{chr(10).join(claim_lines) or '- 없음'}\n\n"
            f"응답 의무:\n{chr(10).join(obligation_lines) or '- 없음'}\n"
            f"공개 투표 의향: {', '.join(intentions) or '없음'}\n"
            f"이미 반복 중인 쟁점: {', '.join(repeated_topics) or '없음'}\n"
            f"현재 경쟁 의제: {', '.join(agenda_lines) or '없음'}\n"
            f"최근 한 대상 집중도: {state.conversation_state.get('recent_target_concentration', 0)}\n"
            f"현재 긴장 사건: {', '.join(dict.fromkeys(tension_cues)) or '없음'}\n"
            f"역할 주장 공개 일관성 검사(진짜 역할 판정 아님): "
            f"{json.dumps(role_claim_checks, ensure_ascii=False) if role_claim_checks else '없음'}"
        )

    def _private_context(self, state: GameState, actor: Player) -> str:
        known = []
        living_ids = {player.id for player in state.players if player.alive}
        if actor.role == Role.MAFIA:
            allies = [p.name for p in state.players if p.role == Role.MAFIA and p.id != actor.id]
            known.append(f"동료 마피아: {', '.join(allies)}")
        if actor.role == Role.POLICE:
            results = {
                player_name(state, pid): result
                for pid, result in actor.investigation_results.items()
            }
            known.append(f"조사 결과: {json.dumps(results, ensure_ascii=False)}")
        if actor.role == Role.DOCTOR:
            known.append("당신은 의사이며 밤마다 생존자 한 명(자기 자신 포함)을 보호할 수 있습니다.")
        relevant_names = {
            player.name for player in state.players
            if player.id == actor.dialogue_target or player.name in actor.current_plan
        }
        attention_keywords = {
            "consistency": ("투표", "바꿨", "정정", "주장", "처형"),
            "cautious_reveal": ("경찰", "의사", "조사", "역할", "마피아"),
            "independent": ("몰", "다수", "표", "반대", "의심"),
            "interrogator": ("?", "왜", "질문", "답", "설명"),
            "late_game": ("처형", "사망", "투표", "조사", "밤"),
            "relationship": ("편들", "반대", "지목", "지원", "몰"),
            "evidence": ("조사", "결과", "투표", "주장", "확인"),
            "adaptive": ("바꿨", "정정", "투표", "몰", "반대"),
        }.get(actor.strategy.key, ())
        origin_ids = set(actor.narrative.origin_event_ids)
        scored_memories = []
        total_memories = max(1, len(actor.private_memories))
        for index, memory in enumerate(actor.private_memories):
            if not memory.startswith(f"{state.round}일차"):
                continue
            score = index / total_memories * 0.8
            score += sum(3.0 for name in relevant_names if name in memory)
            score += sum(1.1 for keyword in attention_keywords if keyword in memory)
            score += sum(3.5 for event_id in origin_ids if event_id in memory)
            scored_memories.append((score, index, memory))
        selected_memories = sorted(
            sorted(scored_memories, reverse=True)[:6],
            key=lambda item: item[1],
        )
        relevant_memories = [memory for _, _, memory in selected_memories]
        belief_summary = [
            {
                "player": player_name(state, entry.player_id),
                "mafia_probability": round(entry.mafia_probability, 2),
                "confidence": round(entry.confidence, 2),
                "reason": entry.reason,
            }
            for entry in sorted(
                actor.belief_state.values(),
                key=lambda item: item.confidence,
                reverse=True,
            )[:5]
            if entry.player_id in living_ids
        ]
        known.append(
            f"완료된 이전 날짜 수: {len(actor.round_summaries)}. "
            "과거 원문 대신 공개 컨텍스트의 검증된 D번호 전날 결산표만 사용한다."
        )
        known.append(f"현재 쟁점 관련 기억: {json.dumps(relevant_memories, ensure_ascii=False)}")
        known.append(f"근거 기반 믿음: {json.dumps(belief_summary, ensure_ascii=False)}")
        known.append(
            "나만의 판단 편향(사실이 아니라 해석에만 적용): "
            + actor.cognitive_bias.model_dump_json()
        )
        known.append(
            "최근 관계 사건: "
            + json.dumps(
                [
                    {
                        "상대": player_name(state, item.counterpart_id),
                        "종류": item.kind,
                        "사건": item.source_event_id,
                        "요약": item.summary,
                    }
                    for item in actor.relationship_events[-6:]
                    if item.counterpart_id in living_ids
                ],
                ensure_ascii=False,
            )
        )
        narrative_summary = {
            "primary_suspect": player_name(state, actor.narrative.primary_suspect),
            "primary_reason": actor.narrative.primary_reason,
            "secondary_suspect": player_name(state, actor.narrative.secondary_suspect),
            "secondary_reason": actor.narrative.secondary_reason,
            "intended_vote": player_name(state, actor.narrative.intended_vote),
            "role_hypotheses": {
                player_name(state, target): hypothesis
                for target, hypothesis in actor.narrative.role_hypotheses.items()
                if target in living_ids
            },
            "what_changed_today": actor.narrative.what_changed_today,
            "previous_stance_targets": [
                player_name(state, target)
                for target in list(actor.narrative.public_stances)[-4:]
                if target in living_ids
            ],
            "unresolved_goal": actor.narrative.unresolved_goal,
            "cover_role": actor.narrative.cover_role,
            "cover_results": actor.narrative.cover_results,
            "last_updated_round": actor.narrative.last_updated_round,
        }
        known.append(
            "이어가야 할 개인 서사(과거 대사 원문 없음): "
            + json.dumps(narrative_summary, ensure_ascii=False)
        )
        known.append(f"최근 사용한 대화 행동: {json.dumps(actor.recent_speech_acts[-5:], ensure_ascii=False)}")
        known.append(
            "최근 결정 종류: "
            + json.dumps(
                [entry.split(":", 1)[0] for entry in actor.decision_history[-5:]],
                ensure_ascii=False,
            )
        )
        known.append(f"현재 계획: {actor.current_plan or '아직 정하지 않음'}")
        known.append(f"생존자 관계: {json.dumps({pid: value for pid, value in actor.relationship_state.items() if pid in living_ids}, ensure_ascii=False)}")
        known.append(f"생존자 의심도: {json.dumps({pid: value for pid, value in actor.suspicion.items() if pid in living_ids}, ensure_ascii=False)}")
        return "\n".join(known)

    def _role_strategy_context(self, state: GameState, actor: Player) -> str:
        if actor.role == Role.MAFIA:
            own_cover = state.mafia_team_plan.get("cover_stories", {}).get(actor.id, {})
            return (
                "마피아 전략: 동료의 정체와 팀 계획을 공개하지 않는다. "
                "동료를 매번 무조건 감싸지 말고 팀의 claim_story와 이전 공개 발언을 일관되게 유지한다. "
                "자신의 cover_role, claimed_results, public_anchor는 다음 날에도 이유 없이 바꾸지 않는다. "
                f"내 위장 서사={json.dumps(own_cover, ensure_ascii=False)}. "
                f"팀 계획={json.dumps(state.mafia_team_plan, ensure_ascii=False)}"
            )
        if actor.role == Role.POLICE:
            unshared = {
                player_name(state, target): result
                for target, result in actor.investigation_results.items()
                if target not in actor.shared_investigation_results
            }
            return (
                "경찰 전략: 조사 결과가 마피아이거나 처형을 뒤집을 가치가 크거나 가짜 경찰과 충돌할 때 공개를 우선한다. "
                "시민·의사 결과는 공개로 인해 그 사람이 밤 공격 대상이 될 위험을 고려한다. "
                f"아직 공개하지 않은 결과={json.dumps(unshared, ensure_ascii=False)}"
            )
        if actor.role == Role.DOCTOR:
            return (
                "의사 전략: 초반에는 생존을 위해 역할을 숨길 수 있지만, 자신에게 처형 압박이 몰리거나 "
                "가짜 의사가 나오거나 공개로 판세를 바꿀 수 있으면 직접 '내가 의사'라고 주장할 수 있다. "
                "공개할 때는 실제로 하지 않은 보호 성공이나 보호 대상을 만들지 않는다. 공개 경찰 후보와 "
                "공격받을 가능성이 큰 사람을 보호하되 가짜 역할 주장 가능성과 이전 보호 반복을 함께 고려한다."
            )
        return (
            "시민 전략: 비공개 역할 정보가 없다는 사실을 지킨다. 압박을 받으면 자신은 시민이라고 직접 주장할 수 있고, "
            "그와 별개로 공개 발언 근거가 있는 생존자 한 명을 마피아 같다고 의심할 수 있다. 역할 주장은 확정 사실이 아니라 공개 주장으로 다루고, "
            "주장 날짜·가능한 조사 횟수·이전 투표·경쟁 주장과의 모순을 비교한다. 개인 편향 때문에 해석을 틀릴 수는 있지만 "
            "존재하지 않는 사건을 만들 수는 없다."
        )

    @staticmethod
    def _voice_fingerprint(actor: Player) -> str:
        length = (
            "대부분 4~9어절의 짧은 문장"
            if actor.personality.talkativeness < 0.48
            else "한 문장 중심, 필요할 때만 짧은 두 번째 문장"
        )
        force = (
            "돌려 말하지 않고 결론부터 말함"
            if actor.personality.aggressiveness >= 0.66
            else "확신이 낮으면 머뭇거리거나 여지를 남김"
        )
        register = (
            "차분한 편한 존댓말"
            if actor.strategy.key == "evidence"
            else "친구 사이의 자연스러운 반말"
        )
        return f"{length}; {force}; {register}; 자기 말버릇을 유지하되 다른 사람 문장을 따라 하지 않음"

    @staticmethod
    def _sounds_like_moderator(statement: str) -> bool:
        patterns = (
            r"다들.{0,16}(?:말해|얘기해|한마디)",
            r"한\s*명씩",
            r"(?:그|이)\s*얘기(?:는|를)?\s*여기까지",
            r"(?:자유롭게|차례대로)\s*(?:말|반론|얘기)",
            r"다른\s*사람(?:도|부터)?\s*(?:말|얘기)",
            r"한\s*사람\s*얘기만\s*하지\s*말고",
            r"(?:이제|다음으로).{0,16}(?:보자|말해|넘어가)",
            r"토론(?:을|은)?\s*(?:이어|끝|정리)",
        )
        return any(re.search(pattern, statement) for pattern in patterns)

    @staticmethod
    def _sounds_over_analytical(statement: str) -> bool:
        """Reject report-like abstractions that make short game chat hard to follow."""
        hard_patterns = (
            r"(?:대화|투표)?\s*흐름",
            r"검증(?:할|해야|지점|과정)",
            r"(?:그|이)\s*쪽부터\s*(?:봤|본|보는).{0,10}(?:핵심|이유)",
            r"한쪽(?:으로|이)\s*(?:정리|확정)",
            r"공개\s*기록",
            r"판단\s*기준",
            r"신중론",
            r"사실상\s*결론\s*미루기",
            r"앞뒤가\s*안\s*맞는\s*말은\s*못\s*찾",
        )
        if any(re.search(pattern, statement) for pattern in hard_patterns):
            return True
        abstract_terms = {
            term for term in (
                "관점", "쟁점", "핵심", "구체적", "가능성", "방향", "해석",
                "근거가 연결", "입장 정리",
            )
            if term in statement
        }
        return len(abstract_terms) >= 2

    @staticmethod
    def _semantic_signature(state: GameState, statement: str) -> str | None:
        text = re.sub(r"\s+", " ", statement).strip()
        police_context = any(word in text for word in ("경찰", "조사", "사칭"))
        if police_context:
            if any(word in text for word in ("맞다면", "사실이면", "일단 믿")):
                return "police:conditional_or_accept"
            if any(word in text for word in ("사칭", "진짜 경찰", "보장", "못 믿", "안 믿")):
                return "police:distrust"
        named_target = next(
            (player.id for player in state.players if player.name in text),
            "none",
        )
        if any(word in text for word in ("좀 더 보", "더 들어", "보류", "아직 모르", "확신 없")):
            return "wait"
        if "?" in text or any(word in text for word in ("왜", "뭐야", "말해봐")):
            return f"question:{named_target}"
        if any(word in text for word in ("몰린", "몰아", "따라 찍")):
            return "bandwagon"
        if any(word in text for word in ("걸려", "수상", "의심")) and named_target != "none":
            return f"suspicion:{named_target}"
        return None

    @classmethod
    def _too_semantically_repetitive(cls, state: GameState, statement: str) -> bool:
        signature = cls._semantic_signature(state, statement)
        if not signature:
            return False
        normalized = re.sub(r"\s+", " ", statement).strip()
        recent = [
            re.sub(r"^[^:]{1,20}:\s*", "", event.text)
            for event in state.events
            if event.round == state.round
            and event.kind in {"speech", "reaction", "rebuttal", "final_statement"}
        ][-6:]
        for previous in recent:
            if cls._semantic_signature(state, previous) != signature:
                continue
            similarity = difflib.SequenceMatcher(
                None,
                normalized,
                re.sub(r"\s+", " ", previous).strip(),
            ).ratio()
            # 같은 결론 자체는 허용하되, 같은 안전 문구나 같은 문장 골격의
            # 재생산은 막는다.
            if signature == "wait" or similarity >= 0.46:
                return True
        return False

    @staticmethod
    def _is_vacuous_deferral(
        state: GameState,
        statement: str,
        target: str | None = None,
    ) -> bool:
        """Block day-two-and-later filler that never changes a decision."""
        if state.round == 1 and state.phase not in {Phase.REBUTTAL, Phase.FINAL_STATEMENT}:
            return False
        deferral = re.search(
            r"(?:결론|판단).{0,8}(?:못|어렵)|더\s*(?:보|들어)|보류|"
            r"아직\s*(?:모르|감이|확신)|확신(?:은|이)?\s*없|지켜보|다음\s*말",
            statement,
        )
        if not deferral:
            return False
        living_named = any(
            player.alive and player.name in statement
            for player in state.players
        ) or bool(
            target and any(player.id == target and player.alive for player in state.players)
        )
        decision = re.search(
            r"(?:투표|처형|마피아\s*같|제일\s*(?:수상|의심)|지금은\s*\S+\s*쪽|"
            r"유지|바꿀|철회|사칭|믿어)",
            statement,
        )
        return not (living_named and decision)

    @staticmethod
    def _misreads_police_claim(state: GameState, statement: str) -> bool:
        """경찰의 조사 주장을 일반적인 성급한 추론으로 오독한 문장을 막는다."""
        recent_claims = [
            claim for claim in state.role_claim_records
            if claim.round == state.round and claim.role == "police" and claim.claimed_results
        ]
        for claim in recent_claims[-2:]:
            claimant = player_name(state, claim.actor)
            if claimant not in statement:
                continue
            treats_as_conclusion = re.search(
                rf"{re.escape(claimant)}.{{0,30}}(?:바로|갑자기|성급하게).{{0,12}}(?:단정|결론|몰아)",
                statement,
            )
            acknowledges_claim = any(
                marker in statement
                for marker in ("경찰", "조사", "사칭", "진짜", "가짜", "주장", "믿")
            )
            if treats_as_conclusion and not acknowledges_claim:
                return True
        return False

    @staticmethod
    def _too_similar_to_recent(state: GameState, statement: str) -> bool:
        recent = [
            re.sub(r"^[^:]{1,20}:\s*", "", event.text)
            for event in state.events
            if event.kind in {"speech", "reaction", "rebuttal", "final_statement"}
        ][-4:]
        normalized = re.sub(r"\s+", " ", statement).strip()
        return any(
            difflib.SequenceMatcher(None, normalized, re.sub(r"\s+", " ", text).strip()).ratio()
            >= 0.62
            for text in recent
        )

    @staticmethod
    def _treats_dead_player_as_active(state: GameState, statement: str) -> bool:
        active_markers = (
            "의심", "수상", "투표", "찍", "몰아", "답해", "말해", "물어",
            "같은 쪽", "다시 볼", "지켜볼", "설명해", "왜 ", "후보", "선택",
            "입장", "생각", "의견", "반응", "해명", "답변", "지목", "보자",
        )
        historical_markers = (
            "죽기 전", "사망 전", "제거되기 전", "처형 전", "남긴 말", "과거 발언",
            "어제 했던 말", "생전에",
        )
        return any(
            any(
                player.name in clause
                and any(marker in clause for marker in active_markers)
                and not any(marker in clause for marker in historical_markers)
                for clause in re.split(r"[.!?。]|(?:지만|그런데|근데)", statement)
            )
            for player in state.players
            if not player.alive
        )

    @staticmethod
    def _ungrounded_attributions(
        state: GameState,
        actor: Player,
        statement: str,
        evidence_event_ids: list[str],
        target: str | None = None,
        evidence_by_player: dict[str, list[str]] | None = None,
    ) -> list[str]:
        """Return names whose alleged words/reactions are not backed by cited events."""
        speech_events = {
            event.id: event
            for event in ChatKUAgentProvider._grounded_evidence_events(state, actor)
            if event.actor
        }
        evidence_by_player = evidence_by_player or {}
        all_evidence_ids = [
            *evidence_event_ids,
            *(event_id for ids in evidence_by_player.values() for event_id in ids),
        ]
        invalid_ids = [event_id for event_id in all_evidence_ids if event_id not in speech_events]
        cited_actors = {
            player_id
            for player_id, event_ids in evidence_by_player.items()
            if any(
                event_id in speech_events and speech_events[event_id].actor == player_id
                for event_id in event_ids
            )
        }
        attribution_markers = (
            "말했", "말한", "한 말", "입장", "반응", "주장", "근거", "설명",
            "먼저 봤", "본 건", "본 거", "봤", "지목", "몰아", "방어", "태도",
            "바꿨", "투표했", "찍었",
        )
        problems: list[str] = [f"존재하지 않는 event_id:{event_id}" for event_id in invalid_ids]
        participant_ids = {player.id for player in state.players}
        for player_id, event_ids in evidence_by_player.items():
            if player_id not in participant_ids:
                problems.append(f"존재하지 않는 player id:{player_id}")
                continue
            if any(
                event_id in speech_events and speech_events[event_id].actor != player_id
                for event_id in event_ids
            ):
                problems.append(f"발언자와 근거 ID 불일치:{player_name(state, player_id)}")
        for player in state.players:
            if player.id == actor.id or player.name not in statement:
                continue
            subject_match = re.search(
                rf"{re.escape(player.name)}(?:님)?(?:은|는|이|가|도|의|쪽|\s*,)",
                statement,
            )
            nearby = (
                statement[subject_match.start():subject_match.end() + 36]
                if subject_match else ""
            )
            if nearby and any(marker in nearby for marker in attribution_markers) and player.id not in cited_actors:
                problems.append(player.name)

            has_spoken = any(event.actor == player.id for event in speech_events.values())
            silent_subject = re.search(
                rf"{re.escape(player.name)}(?:님)?(?:은|는|이|가|도|만|부터|쪽)",
                statement,
            )
            explicit_silence = re.search(
                rf"{re.escape(player.name)}.{{0,16}}(?:아직\s*(?:말|발언)|말\s*(?:안|없)|발언\s*(?:안|없)|한마디도\s*안)",
                statement,
            )
            asks_new_opinion = (
                "?" in statement
                and re.search(
                    rf"{re.escape(player.name)}.{{0,24}}(?:어떻게 생각|의견|생각은|한마디|말해|궁금)",
                    statement,
                )
            )
            if (
                not has_spoken
                and silent_subject
                and not explicit_silence
                and not asks_new_opinion
            ):
                problem = f"무발언자 평가:{player.name}"
                if problem not in problems:
                    problems.append(problem)

        second_person_claim = re.search(
            r"(네가|당신이|아까|방금).{0,12}(말|설명|주장|반응|입장)", statement
        )
        if second_person_claim and target and target not in cited_actors:
            target_name = player_name(state, target)
            if target_name not in problems:
                problems.append(target_name)
        return problems

    @staticmethod
    def _safe_fallback(state: GameState, actor: Player) -> AgentSpeech:
        if state.phase == Phase.CANDIDATE_DEFENSE:
            return AgentSpeech(
                public_statement=candidate_defense_text(state, actor),
                private_note="검증 실패 후 실제 지목 상황에 기반한 최후 변론으로 대체했다.",
            )
        valid_target = next(
            (
                player for player in state.players
                if player.alive and player.id == actor.dialogue_target and player.id != actor.id
            ),
            None,
        )
        if valid_target is None and state.round >= 2:
            candidate_ids = [
                actor.narrative.intended_vote,
                actor.narrative.primary_suspect,
                actor.narrative.secondary_suspect,
            ]
            valid_target = next(
                (
                    player for target_id in candidate_ids
                    for player in state.players
                    if player.id == target_id and player.alive and player.id != actor.id
                ),
                None,
            )
        if valid_target is None and state.round >= 2:
            beliefs = sorted(
                (
                    belief for belief in actor.belief_state.values()
                    if any(
                        player.id == belief.player_id and player.alive and player.id != actor.id
                        for player in state.players
                    )
                ),
                key=lambda belief: (belief.mafia_probability, belief.confidence),
                reverse=True,
            )
            if beliefs:
                valid_target = next(
                    player for player in state.players if player.id == beliefs[0].player_id
                )
        if valid_target and actor.last_dialogue_intent in {
            "form_suspect", "commit_execution", "commit_vote", "compare_candidates"
        } or (valid_target and state.round >= 2):
            committing = (
                actor.last_dialogue_intent in {"commit_execution", "commit_vote"}
                or state.phase in {Phase.REBUTTAL, Phase.FINAL_STATEMENT}
            )
            if committing:
                options = [
                    f"난 오늘 {valid_target.name}에게 투표할게. 지금은 그쪽 의심이 제일 커.",
                    f"지금 한 명 고르면 {valid_target.name}야. 난 오늘 그쪽으로 갈래.",
                    f"확신이 다 찬 건 아니지만 오늘은 {valid_target.name}를 처형 후보로 보겠어.",
                    f"내 표는 {valid_target.name} 쪽이야. 지금은 다른 후보보다 더 수상해.",
                ]
            else:
                options = [
                    f"지금은 {valid_target.name}가 제일 마피아 같아. 오늘 나온 말이 가장 걸려.",
                    f"난 우선 {valid_target.name} 쪽을 의심할게. 다른 후보보다 말이 덜 납득돼.",
                    f"현재 내 첫 후보는 {valid_target.name}야. 새 얘기가 없으면 이 생각을 유지할래.",
                    f"아직 바뀔 수는 있어도 지금 가장 수상한 사람은 {valid_target.name}야.",
                ]
            offset = sum(ord(char) for char in f"{actor.id}:{state.round}") % len(options)
            ordered = options[offset:] + options[:offset]
            statement = next(
                (
                    option for option in ordered
                    if not ChatKUAgentProvider._too_similar_to_recent(state, option)
                ),
                ordered[0],
            )
            return AgentSpeech(
                public_statement=statement,
                target=valid_target.id,
                suspicion_updates={valid_target.id: 0.05},
                private_note="검증 실패 뒤에도 현재 의심 대상을 숨기지 않고 말했다.",
            )
        by_style = {
            "consistency": [
                "지금 나온 얘기엔 딱 걸리는 모순은 없어.",
                "아직 앞뒤가 안 맞는 말은 못 찾겠어.",
            ],
            "cautious_reveal": [
                "음, 난 아직 좀 모르겠어.",
                "조금만 더 보고 정할게.",
            ],
            "independent": [
                "난 아직 어느 쪽도 확신 안 해.",
                "지금 분위기만 따라가진 않을래.",
            ],
            "interrogator": [
                "지금은 새로 물을 만한 게 없네.",
                "난 같은 질문을 또 하진 않을게.",
            ],
            "late_game": [
                "일단 보류.",
                "난 지금은 더 안 얹을게.",
            ],
            "relationship": [
                "난 아직 누구 편을 들지 모르겠어.",
                "난 지금 한쪽만 몰린 분위기가 좀 불편해.",
            ],
            "evidence": [
                "현재로서는 판단을 보류하겠습니다.",
                "지금 나온 내용만으로는 결론을 못 내리겠습니다.",
            ],
            "adaptive": [
                "아직 감이 안 와. 더 보자.",
                "뭐, 지금 정하기엔 좀 이르네.",
            ],
        }
        final_options = [
            "끝까지 고민되네. 아직 확신은 없어.",
            "지금 고르라면 확실한 쪽은 없어.",
            "마지막까지 좀 애매하네.",
        ]
        options = (
            final_options
            if state.phase.value == "final_statement"
            else by_style.get(actor.strategy.key, ["아직은 좀 더 볼게."])
        )
        offset = sum(ord(char) for char in actor.id) % len(options)
        ordered = options[offset:] + options[:offset]
        statement = next(
            (
                option for option in ordered
                if not ChatKUAgentProvider._too_similar_to_recent(state, option)
                and not ChatKUAgentProvider._too_semantically_repetitive(state, option)
            ),
            ordered[0],
        )
        return AgentSpeech(
            public_statement=statement,
            private_note="검증되지 않은 인용 없이 현재 판단만 말했다.",
        )

    async def _json_call(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        model: str | None = None,
    ) -> dict:
        payload = {
            "model": model or settings.chatku_model,
            "temperature": (
                settings.chatku_temperature if temperature is None else temperature
            ),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        }
        async with CHATKU_CONCURRENCY_LIMIT:
            response = await self.client.post(
                "chat/completions",
                json=payload,
                timeout=min(settings.chatku_timeout_seconds, 28.0),
            )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not match:
                raise RuntimeError(f"JSON 응답 파싱 실패: {content}")
            return json.loads(match.group(0))

    def _validate_assessment(
        self,
        state: GameState,
        actor: Player,
        assessment: AgentAssessment,
    ) -> AgentAssessment:
        valid_players = {
            player.id for player in state.players
            if player.alive and player.id != actor.id
        }
        grounded_events = {
            event.id: event for event in self._grounded_evidence_events(state, actor)
        }
        if assessment.target not in valid_players:
            assessment.target = None

        valid_claims = []
        for claim in assessment.claims:
            if claim.subject not in valid_players:
                continue
            evidence = [
                event_id for event_id in claim.evidence_event_ids
                if event_id in grounded_events
                and grounded_events[event_id].actor == claim.subject
            ][:4]
            if not evidence:
                continue
            claim.evidence_event_ids = evidence
            valid_claims.append(claim)
        assessment.claims = valid_claims[:4]

        valid_updates = []
        for update in assessment.belief_updates:
            if update.player_id not in valid_players:
                continue
            update.evidence_event_ids = [
                event_id for event_id in update.evidence_event_ids
                if event_id in grounded_events
            ][:5]
            private_role_evidence = (
                actor.role == Role.POLICE
                and update.player_id in actor.investigation_results
            ) or (
                actor.role == Role.MAFIA
                and any(
                    player.id == update.player_id and player.role == Role.MAFIA
                    for player in state.players
                )
            )
            if not update.evidence_event_ids and not private_role_evidence:
                update.confidence = min(update.confidence, 0.25)
            valid_updates.append(update)
        assessment.belief_updates = valid_updates[:5]

        current_primary = actor.narrative.primary_suspect
        changing_primary = bool(
            current_primary
            and assessment.target
            and assessment.target != current_primary
            and assessment.speech_act in {"accuse", "challenge", "commit_vote"}
            and actor.last_dialogue_intent not in {
                "role_claim_skeptic", "role_claim_conditional", "question_police",
                "weigh_police", "challenge_claim", "compare_candidates",
            }
        )
        if changing_primary:
            start = max(0, actor.narrative.primary_set_event_index + 1)
            cited_ids = {
                event_id
                for claim in assessment.claims
                for event_id in claim.evidence_event_ids
            } | {
                event_id
                for update in assessment.belief_updates
                for event_id in update.evidence_event_ids
            }
            qualifying = any(
                event.round >= actor.narrative.last_updated_round
                and (
                    event.kind in {"night_kill", "doctor_save", "elimination"}
                    or event.metadata.get("public_role_claim")
                    or (
                        event.id in cited_ids
                        and event.actor != actor.id
                        and (
                            event.actor in {current_primary, assessment.target}
                            or event.target in {
                                actor.id, current_primary, assessment.target
                            }
                        )
                    )
                )
                for event in state.events[start:]
            )
            if not qualifying:
                rejected_target = assessment.target
                assessment.target = current_primary
                assessment.stance = (
                    f"새로 바꿀 근거가 없어 기존의 "
                    f"{player_name(state, current_primary)} 의심을 유지한다."
                )
                assessment.belief_updates = [
                    update for update in assessment.belief_updates
                    if update.player_id != rejected_target
                ]

        # Only rule-critical obligations may constrain the assessment. Ordinary
        # accuse/question/support/redirect choices belong to the player model.
        forced_intents = {
            "answer": "answer",
            "respond": "defend",
            "evade": "defend",
            "challenge_claim": "challenge",
            "counterclaim_role": "reveal_role",
            "counter_bandwagon": "redirect",
            "share_investigation": "reveal_role",
            "deny_investigation": "defend",
            "question_police": "challenge",
            "weigh_police": "challenge",
            "claim_role": "reveal_role",
            "clarify_role_inference": "question",
            "explain_change": "answer",
            "explain_vote": "answer",
            "explain_claim": "answer",
            "bluff": "reveal_role",
            "respond_pressure": "defend",
            "form_suspect": "accuse",
            "commit_execution": "commit_vote",
            "compare_candidates": "accuse",
            "commit_vote_change": "commit_vote",
            "assess_role_claim": (
                "support" if actor.cognitive_bias.authority_trust >= 0.55 else "challenge"
            ),
            "role_claim_skeptic": "challenge",
            "role_claim_conditional": "support",
        }
        if actor.last_dialogue_intent in forced_intents:
            assessment.speech_act = forced_intents[actor.last_dialogue_intent]
            if actor.dialogue_target in valid_players:
                assessment.target = actor.dialogue_target

        # Final safety veto runs after every director constraint. Silence alone
        # cannot become an accusation, challenge, belief update, or shared agenda.
        all_spoken_ids = {
            event.actor
            for event in state.events
            if event.actor
            and event.round == state.round
            and event.kind in {
                "speech", "reaction", "rebuttal", "final_statement", "candidate_defense"
            }
            and (
                event.metadata.get("grounding_version") == 1
                or any(player.id == event.actor and player.is_human for player in state.players)
            )
        }
        protected_private_target = bool(
            assessment.target
            and (
                actor.role == Role.POLICE
                and assessment.target in actor.investigation_results
            )
        )
        if (
            assessment.target
            and assessment.target not in all_spoken_ids
            and assessment.speech_act in {"accuse", "challenge", "defend", "provoke"}
            and not protected_private_target
        ):
            silent_target = assessment.target
            assessment.speech_act = "observe"
            assessment.target = None
            assessment.stance = "아직 말하지 않은 사람은 판단하지 않고 실제 발언이 나온 뒤 보겠다."
            assessment.claims = []
            assessment.belief_updates = [
                update for update in assessment.belief_updates
                if update.player_id != silent_target
            ]
            assessment.confidence = min(assessment.confidence, 0.2)
        return assessment

    async def _assess_dialogue(
        self,
        state: GameState,
        actor: Player,
        phase_label: str,
    ) -> AgentAssessment:
        system = f"""
당신은 마피아 게임 참가자 {actor.name}의 비공개 상황 판단 모듈입니다.
대사를 작성하지 말고, 공개 기록과 허용된 개인 정보만으로 다음 행동 계획을 세우십시오.
실제 역할: {actor.role.value}
성격: {actor.personality.model_dump_json()}
전략: {actor.strategy.model_dump_json()}
진행자가 정한 이번 목적: {actor.current_plan or '현재 입장을 정리'}
역할별 전략: {self._role_strategy_context(state, actor)}

규칙:
- 오늘 공개 발언은 E번호, 전날의 검증된 판단·투표·역할 주장은 D번호를 근거로 사용하십시오.
- D번호가 없는 과거 대화 원문을 기억한다고 주장하지 마십시오.
- 말하지 않은 사람의 태도나 반응을 추측하지 마십시오.
- 사실, 타인의 주장, 자신의 추측을 구분하십시오. 사실은 틀리면 안 되지만 사실에 대한 주관적 해석은 편향 때문에 틀릴 수 있습니다.
- 아직 발언하지 않은 사람은 질문으로 의견을 청할 수만 있으며, 침묵만으로 의심도·확신·투표 의향을 올리지 마십시오.
- 개인의 판단 편향과 관계 사건은 mafia_probability와 행동 선택에 반영하되 객관적 사실처럼 말하지 마십시오.
- 이전 공개 입장을 바꾸려면 새 근거를 제시하거나 자신이 성급했다고 인정하십시오.
- 직접 질문을 받았으면 그 질문에 답하는 계획을 우선하십시오.
- 마피아는 동료와 실제 역할을 숨기되 이미 만든 공개 주장과 모순되지 않아야 합니다.
- 경찰과 의사는 개인 정보를 알지만 공개 여부는 생존 위험과 게임 이득을 고려하십시오.
- confidence가 높을수록 반드시 구체적인 근거가 있어야 합니다.
- 이번 발언은 새 근거, 경쟁 가설, 직접 답변, 입장 변경 중 최소 하나를 추가해야 합니다. 어느 것도 없으면 관찰 또는 침묵을 선택하십시오.
- 최근 한 대상 집중도가 높다면 새 사건이 없는 한 주요 의제와 다른 생존자를 검토하십시오.
- 현재 긴장 사건이 있다면 사회자처럼 정리하지 말고 믿음·불신·방어·입장 철회·투표 의향 중 자신의 이해관계가 걸린 반응을 선택하십시오.
- 경찰이 조사 결과를 공개하면 그것은 '갑자기 단정한 일반 추론'이 아니라 진위를 검증해야 할 경찰 주장 사건입니다. 주장자를 믿을지, 사칭을 의심할지, 조사 대상이 반박할지를 판단하십시오.
- 오늘 발언을 우선하고 D번호 전날 결산은 판단의 출발점으로만 쓰십시오. 과거 질문이나 공방을 오늘의 미해결 대화처럼 이어가지 마십시오.
- 2일차 이후 첫 발언이라면 D번호 사실 하나와 오늘 아침 변화를 비교해, 기존 의심을 유지·철회·교체할지 결정하십시오.
- 긴장 사건이 없다면 공격적인 사건이나 역할 충돌을 새로 만들어내지 마십시오.
"""
        user = f"""
현재 단계: {phase_label}
{self._public_context(state, actor)}

개인 정보와 기억:
{self._private_context(state, actor)}

JSON 형식:
{{
  "situation_summary": "확인된 상황의 짧은 요약",
  "speech_act": "observe|accuse|question|answer|defend|support|challenge|withdraw|commit_vote|reveal_role|redirect|provoke|agree|admit_error|demand_role_claim",
  "target": "생존 상대 player id 또는 null",
  "stance": "이번에 공개할 핵심 입장",
  "confidence": 0.0,
  "claims": [{{"subject": "player id", "claim_type": "statement|vote|claim_change", "summary": "실제로 확인한 내용", "evidence_event_ids": ["E번호 또는 D번호"]}}],
  "belief_updates": [{{"player_id": "player id", "mafia_probability": 0.5, "confidence": 0.3, "evidence_event_ids": ["E번호 또는 D번호"], "reason": "판단 이유"}}],
  "should_speak": true,
  "role_action": null
}}
유효한 생존 상대 id: {[p.id for p in living_others(state, actor)]}
"""
        assessment = AgentAssessment.model_validate(
            await self._json_call(
                system,
                user,
                temperature=self._agent_temperature(actor, "analysis"),
                model=settings.chatku_analysis_model,
            )
        )
        for claim in assessment.claims:
            claim.evidence_event_ids, _ = self._resolve_evidence_references(
                state, claim.evidence_event_ids, {}, actor
            )
        for update in assessment.belief_updates:
            update.evidence_event_ids, _ = self._resolve_evidence_references(
                state, update.evidence_event_ids, {}, actor
            )
        return self._validate_assessment(state, actor, assessment)

    async def speak(self, state: GameState, actor: Player, rebuttal: bool = False) -> AgentSpeech:
        identities = {
            "consistency": "직설적인 반말. 실제 모순이 있을 때만 짚고, 없으면 없다고 말한다. 1문장 위주.",
            "cautious_reveal": "말수가 적고 망설임이 있다. 확신이 없으면 4~10어절로 유보하며 남에게 설명을 강요하지 않는다.",
            "independent": "다수 의견에 쉽게 동조하지 않고 필요하면 짧게 정면 반대한다. 단호한 반말 위주.",
            "interrogator": "압박감 있는 짧은 질문을 잘하지만 이미 나온 질문은 반복하지 않는다. 한 번에 한 사람만 묻는다.",
            "late_game": "대부분 짧게 듣고 있다가 중요한 순간에만 한마디 한다. 군더더기 없는 반말.",
            "relationship": "맞장구, 편들기, 중재를 섞어 사람 사이의 대립을 만든다. 친근한 반말 위주.",
            "evidence": "차분한 존댓말. 사실과 추측을 구분하지만 보고서처럼 길게 설명하지 않는다.",
            "adaptive": "분위기에 따라 도발하거나 한발 물러난다. 말투 변화가 크고 때로는 짧게 비꼰다.",
        }
        speaking_style = identities.get(
            actor.strategy.key,
            "친구들과 채팅하듯 짧게 말하며 다른 사람의 문장을 되풀이하지 않는다.",
        )
        conversation_moves = {
            "consistency": "기록 확인 또는 성급한 해석 제지",
            "cautious_reveal": "유보 또는 짧은 동의",
            "independent": "명시적 반대 또는 소수 의견",
            "interrogator": "새로운 쟁점의 단일 질문",
            "late_game": "침묵에 가까운 짧은 관찰",
            "relationship": "누군가를 편들거나 둘 사이를 중재",
            "evidence": "사실과 추측을 한 번 구분",
            "adaptive": "화제 전환, 도발, 또는 갑작스러운 양보",
        }
        conversation_move = conversation_moves.get(actor.strategy.key, "현재 입장을 짧게 표현")
        phase_label = {
            "discussion": "자유 토론",
            "rebuttal": "짧은 반응과 반론",
            "final_statement": "투표 전 마지막 의견",
            "candidate_defense": "처형 후보의 최후 변론",
        }.get(state.phase.value, "자유 토론")
        assessment = await self._assess_dialogue(state, actor, phase_label)
        if state.phase == Phase.CANDIDATE_DEFENSE:
            assessment = AgentAssessment(
                situation_summary=(
                    f"투표 결과 {state.nomination_tally.get(actor.id, 0)}표를 받아 "
                    "처형 후보가 되었고, 처형 반대표를 얻어야 한다."
                ),
                speech_act="defend",
                target=None,
                stance="마피아가 아니라는 점과 자신을 처형하면 안 되는 이유를 직접 호소한다.",
                confidence=0.75,
                should_speak=True,
            )
        system = f"""
당신은 마피아 게임 참가자 {actor.name}입니다.
실제 역할은 {actor.role.value}입니다. 역할 정보는 공개 발언에서 무조건 직접 말할 필요가 없습니다.
성격: {actor.personality.model_dump_json()}
전략: {actor.strategy.model_dump_json()}
이번 발화 스타일: {speaking_style}
고유 문장 리듬: {self._voice_fingerprint(actor)}
이번 Agent의 대화 기능: {conversation_move}
검증된 비공개 행동 계획: {assessment.model_dump_json()}
역할별 전략: {self._role_strategy_context(state, actor)}

규칙:
- 공개된 기록과 자신의 비공개 정보만 사용하십시오.
- 존재하지 않는 발언이나 사건을 만들지 마십시오.
- 객관적 사건은 정확해야 합니다. 다만 같은 사건을 성격·관계·편향 때문에 잘못 해석하거나 성급하게 의심하는 것은 허용됩니다. 추측을 사실처럼 단정하지만 마십시오.
- 다른 참가자의 오늘 발언을 언급할 때는 E번호, 전날의 검증된 판단·투표·역할 주장을 언급할 때는 D번호를 evidence_by_player에 그 사람의 player id와 짝지어 넣으십시오.
- E/D번호가 없거나 해당 번호의 발언자가 일치하지 않으면 그 사람의 과거 발언을 언급하지 마십시오.
- '발언이 전혀 없는 사람'은 말투·태도·무게감·반응을 평가하거나 의심 근거로 삼지 마십시오. 새 의견을 묻거나 아직 말하지 않았다는 사실만 말할 수 있습니다.
- 비공개 개인 메모는 사실 근거로 제공되지 않습니다. 아래 공개 사건, E번호가 붙은 오늘 대화, D번호가 붙은 전날 결산만 과거 사실입니다.
- 사망자는 현재 의심·질문·투표 대상이 아닙니다. 사망자의 과거 발언은 증거로만 짧게 인용하고 대답을 요구하지 마십시오.
- '검증되지 않은 공개 주장'을 확정된 조사 결과처럼 취급하지 마십시오. 진짜 경찰 본인만 자신의 비공개 조사 결과를 사실로 압니다.
- 누군가 경찰 조사 결과를 발표했다면 그 사람의 '성급한 단정'으로 묘사하지 마십시오. 경찰 신분과 조사 주장의 진위를 믿거나 의심하십시오.
- 마피아라면 정체를 숨기고 시민처럼 행동하십시오.
- 경찰이라면 공개 시점의 위험과 이득을 판단하십시오.
- 의사는 압박·맞의사·판세 변화가 있을 때 실제 역할을 공개할 수 있고, 시민은 압박받을 때 시민이라고 주장할 수 있습니다. 역할 공개 뒤에는 왜 지금 밝혔는지 또는 누구를 의심하는지 한 가지를 덧붙이십시오.
- 역할 주장과 마피아 의심은 대화를 끝내는 결론이 아닙니다. 상대의 반박, 맞역할 주장, 조건부 지지로 이어질 여지를 남기십시오.
- 실제 한국인들이 채팅하듯 자연스럽게 말하고, 매번 같은 문장 구조를 반복하지 마십시오.
- 중학생도 한 번에 알아들을 수 있는 쉬운 단어로 말하십시오. 결론을 먼저 말하고 이유는 하나만 붙이십시오.
- '흐름, 검증, 쟁점, 관점, 판단 기준, 핵심, 한쪽으로 정리, 공개 기록' 같은 회의·분석 보고서 표현은 쓰지 마십시오.
- '신중론'처럼 사람의 태도에 이름을 붙이지 말고 '좀 더 지켜보자는 말'처럼 일상적인 표현을 쓰십시오.
- 자기 자신을 언급할 때 자기 이름을 다른 참가자처럼 부르지 말고 반드시 '나', '내가', '나를', '내 쪽'이라고 말하십시오.
- '왜 그쪽부터 봤는지가 핵심'처럼 사람의 판단 과정을 해설하지 말고 '난 그 말을 못 믿겠어. 왜냐하면 …'처럼 직접 말하십시오.
- 기본은 짧은 1문장, 꼭 필요할 때만 2문장으로 말하십시오. 장황한 분석 보고서처럼 말하지 마십시오.
- 반말, 편한 존댓말, 머뭇거림, 짧은 질문을 캐릭터에 맞게 섞어도 됩니다.
- 공개 발언에는 p1, p2 같은 player id나 'player id'라는 표현을 절대 쓰지 말고 반드시 사람 이름만 쓰십시오.
- 공개 발언에는 E1, D2 같은 내부 근거 번호도 절대 쓰지 마십시오.
- 내부 점수, 성격 수치, 전략 이름, JSON 필드명은 공개 발언에서 언급하지 마십시오.
- 바로 앞 발언에 질문이나 지목이 있으면 가능한 한 그 맥락에 반응하십시오.
- 말하기 전에 '최근 대화 연결 관계'에서 자신에게 향한 말과 바로 앞 발언을 먼저 확인하십시오.
- 상대가 실제로 바꾼 발언 기록이 없으면 '말이 바뀌었다', '앞뒤가 다르다'고 지어내지 마십시오.
- 다른 사람의 주장을 언급할 때는 가능하면 그 사람이 실제로 한 말의 핵심을 짧게 이어받으십시오.
- 이미 같은 의심을 말했고 새 근거가 없다면 똑같이 반복하지 말고, 방금 나온 말에 반응하거나 판단을 유보하십시오.
- 앞사람의 문장을 이름만 바꿔 다시 풀어 쓰지 마십시오. 최근 4개 발언과 같은 질문·요청·결론을 반복하면 안 됩니다.
- 다른 사람이 이미 '경찰을 못 믿겠다', '조금 더 보겠다', '한 사람에게 몰렸다'고 말했다면 같은 입장을 다시 말하지 마십시오. 믿어보거나, 당사자를 방어하거나, 다른 용의자를 말하거나, 침묵하십시오.
- '한 줄만 더 말해줘', '순서가 중요해', '왜 먼저 봤는지 풀어줘' 같은 진행자·면접관 말투를 연속해서 사용하지 마십시오.
- 한 발언에서 여러 사람에게 동시에 해명을 요구하지 마십시오. 질문이 필요하면 한 명에게 한 가지만 물으십시오.
- 모든 사람이 분석가일 필요는 없습니다. 반대, 편들기, 짧은 유보, 짜증, 도발, 오해 인정도 실제 대화처럼 허용됩니다.
- 초반에 한 번 판단을 유보할 수는 있지만, 중반 이후에는 '아직 모르겠다'로 끝내지 말고 현재 가장 마피아 같은 사람을 한 명 말하십시오.
- 반론 단계에서는 확신이 낮더라도 현재 처형할 사람을 한 명 선택하십시오. 새 근거 없이 보류로 되돌아가지 마십시오.
- 공개된 경찰·의사·시민 주장이 있다면 필요할 때 그 주장을 믿는지 사칭으로 보는지 분명하게 반응하십시오.
- 역할 주장에 대한 반응 임무를 받지 않았다면 다른 사람의 같은 반응을 따라 반복하지 말고 자신의 용의자 판단을 진행하십시오.
- 누군가의 역할 주장을 못 믿는다는 것과 그 사람이 마피아라는 판단은 별개입니다. 별도의 공개 근거 없이 역할 의심만으로 마피아 1순위로 바꾸지 마십시오.
- 토론 중반 이후에는 현재 가장 마피아 같은 생존자 한 명을 이름으로 직접 말하고, 가능하면 보조 후보와 비교하십시오.
- 이미 투표 대상을 공개했다면 이후의 새 발언·역할 공개·조사 사건이 없는 한 다음 발언과 실제 표에서도 그 대상을 유지하십시오.
- 참가자는 사회자가 아닙니다. 발언 순서를 정하거나 모두에게 말하라고 지시하거나 토론 종료를 선언하지 마십시오.
- 지금 단계가 '처형 후보의 최후 변론'이면 다른 사람을 진행시키거나 새 질문을 하지 말고, 자신이 살아야 하는 이유와 핵심 반박만 말하십시오.
- `최근 사용한 대화 행동`과 같은 행동을 또 선택하지 말고, 가능하면 질문·공격·편들기·인정·도발·유보 중 다른 기능을 수행하십시오.
- `이어가야 할 개인 서사`의 이전 공개 입장과 충돌하면 새 근거를 말하거나 자신이 성급했다고 인정하십시오.
- 긴장감은 감정 수치가 아니라 서로 다른 확신, 직접적인 반대, 역할 공개 위험, 투표 압박에서 만드십시오.
- 현재 긴장 사건에 반응할 때는 토론을 운영하지 말고 자신이 누구를 믿는지, 무엇을 의심하는지, 기존 판단을 유지하거나 바꾸는지만 말하십시오.
- 비공개 정보의 '현재 계획'은 이번 발언의 목적입니다. 계획 자체를 설명하지 말고 자연스러운 대화로 수행하십시오.
- 직접 질문을 받았으면 다른 의심을 말하기 전에 질문에 먼저 답하십시오. 답을 피하라는 계획일 때만 짧게 되묻거나 일부만 답하십시오.
- 이전 투표 의향이나 역할 주장이 바뀌었다면 없던 일처럼 말하지 말고 공개 기록에 근거해 이유를 설명하십시오.
- 역할 주장이 충돌하면 날짜, 조사 대상, 이미 공개된 결과처럼 검증 가능한 내용만 물으십시오.
- 한 사람에게 의견이 몰렸다면 분위기를 반복하지 말고 최초 근거와 따라간 사람을 구분하십시오.
- `현재 경쟁 의제`에서 주요 대상만 되풀이하지 말고, 진행자가 대안 제시를 맡겼다면 반드시 다른 대상이나 다른 쟁점을 꺼내십시오.
- 같은 공개 사건을 새 표현으로 바꾸는 것은 새 근거가 아닙니다. 새 정보가 없다면 확신을 올리거나 같은 질문을 반복하지 마십시오.
- 최종 발언 단계에서는 새 논쟁을 길게 시작하지 말고 현재 선택만 짧게 정리하십시오.
- 실제 숨겨진 사고 과정은 출력하지 말고 게임용 짧은 개인 메모만 작성하십시오.
"""
        user = f"""
현재 단계: {phase_label}
최후 변론 상황: {json.dumps({'candidate': actor.name, 'votes': state.nomination_tally.get(actor.id, 0)}, ensure_ascii=False) if state.phase == Phase.CANDIDATE_DEFENSE else '해당 없음'}
{self._public_context(state, actor)}

비공개 정보:
{self._private_context(state, actor)}

검증된 행동 계획:
{assessment.model_dump_json()}
이 계획의 speech_act, target, stance를 유지하되 계획 JSON 자체는 공개 발언에서 설명하지 마십시오.

다음 JSON 형식으로만 답하십시오.
{{
  "public_statement": "사람 이름만 사용한 짧은 1~2문장의 공개 발언",
  "target": "의심 대상 player id 또는 null",
  "evidence_by_player": {{"언급한 player id": ["그 사람과 연결된 실제 E번호 또는 D번호"]}},
  "suspicion_updates": {{"player id": 0.1}},
  "questions": [{{"target": "질문 대상 player id", "text": "짧은 질문"}}],
  "public_role_claim": "공개적으로 주장한 역할 또는 null",
  "private_note": "짧은 게임용 메모"
}}
유효한 생존 상대 id:
{[p.id for p in living_others(state, actor)]}
"""
        data = await self._json_call(
            system,
            user,
            temperature=self._agent_temperature(actor, "dialogue"),
            model=settings.chatku_dialogue_model,
        )
        speech = AgentSpeech.model_validate(data)
        speech.public_statement = normalize_self_reference(speech.public_statement, actor)
        planned_evidence: dict[str, list[str]] = {}
        for claim in assessment.claims:
            planned_evidence.setdefault(claim.subject, []).extend(claim.evidence_event_ids)
        speech.evidence_by_player = planned_evidence
        speech.evidence_event_ids = [
            event_id for event_ids in planned_evidence.values() for event_id in event_ids
        ]
        if assessment.target is not None:
            speech.target = assessment.target
        speech.evidence_event_ids, speech.evidence_by_player = (
            self._resolve_evidence_references(
                state, speech.evidence_event_ids, speech.evidence_by_player, actor
            )
        )
        similarity_problem = self._too_similar_to_recent(state, speech.public_statement)
        dead_state_problem = self._treats_dead_player_as_active(
            state, speech.public_statement
        )
        moderator_problem = self._sounds_like_moderator(speech.public_statement)
        police_claim_problem = self._misreads_police_claim(state, speech.public_statement)
        analytical_problem = self._sounds_over_analytical(speech.public_statement)
        semantic_repeat_problem = self._too_semantically_repetitive(
            state, speech.public_statement
        )
        vacuous_deferral_problem = self._is_vacuous_deferral(
            state, speech.public_statement, speech.target
        )
        grounding_problems = self._ungrounded_attributions(
            state,
            actor,
            speech.public_statement,
            speech.evidence_event_ids,
            (
                actor.dialogue_target
                if actor.last_dialogue_intent in {"answer", "respond", "evade"}
                else speech.target
            ),
            speech.evidence_by_player,
        )
        if (
            similarity_problem or dead_state_problem or moderator_problem
            or police_claim_problem or analytical_problem
            or semantic_repeat_problem or vacuous_deferral_problem or grounding_problems
        ):
            reasons = []
            if similarity_problem:
                reasons.append("최근 참가자의 말과 의미·문장 구조가 너무 비슷함")
            if dead_state_problem:
                reasons.append("사망자를 현재 의심·질문·투표 대상으로 취급함")
            if moderator_problem:
                reasons.append("참가자가 사회자처럼 발언 순서나 토론 흐름을 지시함")
            if police_claim_problem:
                reasons.append("경찰의 조사 주장을 일반적인 성급한 단정으로 오독함")
            if analytical_problem:
                reasons.append("쉬운 대화가 아니라 회의·분석 보고서처럼 말함")
            if semantic_repeat_problem:
                reasons.append("최근 다른 참가자와 같은 결론을 표현만 바꿔 반복함")
            if vacuous_deferral_problem:
                reasons.append("2일차 이후에도 후보·입장 변화 없이 더 보겠다는 말로만 끝남")
            if grounding_problems:
                reasons.append(
                    "실제 event_id 근거 없이 발언·반응을 지어낸 사람: "
                    + ", ".join(grounding_problems)
                )
            retry_user = f"""
{user}

방금 만든 초안은 다음 이유로 사용할 수 없습니다: {', '.join(reasons)}
{speech.public_statement}
생존자와 사망자를 정확히 구분하고, 오늘 발언은 E번호, 전날 결산은 D번호를 evidence_by_player에 정확히 짝지으십시오.
근거 E/D번호가 없다면 그 사람이 말했다거나 반응했다는 내용을 완전히 빼고, 현재 자기 의견만 1문장으로 쓰십시오.
"""
            speech = AgentSpeech.model_validate(
                await self._json_call(
                    system,
                    retry_user,
                    temperature=self._agent_temperature(actor, "dialogue"),
                    model=settings.chatku_dialogue_model,
                )
            )
            speech.public_statement = normalize_self_reference(speech.public_statement, actor)
            speech.evidence_by_player = planned_evidence
            speech.evidence_event_ids = [
                event_id for event_ids in planned_evidence.values() for event_id in event_ids
            ]
            if assessment.target is not None:
                speech.target = assessment.target
            speech.evidence_event_ids, speech.evidence_by_player = (
                self._resolve_evidence_references(
                    state, speech.evidence_event_ids, speech.evidence_by_player, actor
                )
            )
        grounding_target = (
            actor.dialogue_target
            if actor.last_dialogue_intent in {"answer", "respond", "evade"}
            else speech.target
        )
        if (
            self._too_similar_to_recent(state, speech.public_statement)
            or self._treats_dead_player_as_active(state, speech.public_statement)
            or self._sounds_like_moderator(speech.public_statement)
            or self._misreads_police_claim(state, speech.public_statement)
            or self._sounds_over_analytical(speech.public_statement)
            or self._too_semantically_repetitive(state, speech.public_statement)
            or self._is_vacuous_deferral(state, speech.public_statement, speech.target)
            or self._ungrounded_attributions(
                state,
                actor,
                speech.public_statement,
                speech.evidence_event_ids,
                grounding_target,
                speech.evidence_by_player,
            )
        ):
            speech = self._safe_fallback(state, actor)
            speech.safe_fallback_used = True
        speech.assessment = assessment
        speech.validation_retry_count = 1 if (
            similarity_problem or dead_state_problem or moderator_problem
            or police_claim_problem or analytical_problem
            or semantic_repeat_problem or vacuous_deferral_problem or grounding_problems
        ) else 0
        speech.prompt_version = state.prompt_version
        if speech.public_role_claim not in {None, *(role.value for role in Role)}:
            speech.public_role_claim = None
        speech.questions = speech.questions[:1]
        if actor.last_dialogue_intent == "opening":
            speech.target = None
            speech.questions = []
        if state.phase == Phase.CANDIDATE_DEFENSE:
            speech.target = None
            speech.questions = []
        if (
            actor.last_dialogue_intent == "share_investigation"
            and actor.dialogue_target in actor.investigation_results
        ):
            result = actor.investigation_results[actor.dialogue_target]
            target_name = player_name(state, actor.dialogue_target)
            speech.public_statement = (
                f"나 경찰이야. 어젯밤 {target_name} 조사했고 역할은 "
                f"{ROLE_KOREAN.get(result, result)}였어."
            )
            speech.target = actor.dialogue_target
            speech.public_role_claim = "police"
            speech.questions = []
        if actor.last_dialogue_intent == "counterclaim_role" and actor.role in {Role.POLICE, Role.DOCTOR}:
            claimant_name = player_name(state, actor.dialogue_target)
            role_label = ROLE_KOREAN[actor.role.value]
            speech.public_statement = (
                f"잠깐, 내가 {role_label}인데? {claimant_name} 주장은 그대로 믿으면 안 돼."
            )
            speech.target = actor.dialogue_target
            speech.public_role_claim = actor.role.value
            speech.questions = []
        if actor.last_dialogue_intent == "claim_role" and actor.role in {Role.CITIZEN, Role.DOCTOR}:
            role_label = ROLE_KOREAN[actor.role.value]
            if actor.role == Role.DOCTOR:
                speech.public_statement = (
                    "나 의사야. 지금 밝히는 건 위험하지만 나를 보내면 오늘 밤 보호도 사라져."
                )
                speech.target = None
            else:
                speech.public_statement = sanitize_public_text(
                    state,
                    speech.public_statement
                    if "시민" in speech.public_statement
                    else f"난 시민이야. {speech.public_statement}",
                )
            speech.public_role_claim = actor.role.value
        if actor.last_dialogue_intent == "deny_investigation":
            claimant_name = player_name(state, actor.dialogue_target)
            speech.public_statement = (
                f"난 마피아 아니야. {claimant_name}가 진짜 경찰인지부터 확인해야 돼."
            )
            speech.target = actor.dialogue_target
            speech.questions = []
        if actor.last_dialogue_intent == "question_police":
            claimant_name = player_name(state, actor.dialogue_target)
            speech.public_statement = (
                f"{claimant_name}가 진짜 경찰이라는 보장은 없잖아. 난 사칭 가능성도 볼래."
            )
            speech.target = actor.dialogue_target
            speech.questions = []
        if actor.last_dialogue_intent == "weigh_police":
            claimant_name = player_name(state, actor.dialogue_target)
            speech.public_statement = (
                f"{claimant_name} 말이 맞다면 큰 정보긴 해. 그래도 경찰 주장은 아직 검증해야지."
            )
            speech.target = actor.dialogue_target
            speech.questions = []
        if actor.last_dialogue_intent in {
            "role_claim_skeptic", "role_claim_conditional"
        }:
            claimant_name = player_name(state, actor.dialogue_target)
            claim = next(
                (
                    item for item in reversed(state.role_claim_records)
                    if item.actor == actor.dialogue_target
                ),
                None,
            )
            role_label = ROLE_KOREAN.get(claim.role, claim.role) if claim else "역할"
            speech.public_statement = (
                f"{claimant_name}가 진짜 {role_label}인지는 아직 못 믿겠어. 사칭일 수도 있잖아."
                if actor.last_dialogue_intent == "role_claim_skeptic" else
                f"{claimant_name} 말이 맞다면 {role_label} 정보는 중요해. 일단 다른 말과 같이 볼게."
            )
            speech.target = actor.dialogue_target
            speech.questions = []
        if actor.last_dialogue_intent == "bluff" and actor.role == Role.MAFIA:
            cover_role = actor.narrative.cover_role
            if cover_role in {"police", "doctor"}:
                speech.public_role_claim = cover_role
        speech.public_statement = normalize_self_reference(speech.public_statement, actor)
        speech.public_statement = sanitize_public_text(state, speech.public_statement)
        valid_evidence_ids = {
            event.id
            for event in state.events
            if event.actor
            and event.kind in {"speech", "reaction", "rebuttal", "final_statement"}
        }
        speech.evidence_event_ids = [
            event_id for event_id in speech.evidence_event_ids
            if event_id in valid_evidence_ids
        ][:4]
        event_actors = {
            event.id: event.actor
            for event in state.events
            if event.id in valid_evidence_ids
        }
        speech.evidence_by_player = {
            player_id: [
                event_id for event_id in event_ids
                if event_actors.get(event_id) == player_id
            ][:3]
            for player_id, event_ids in speech.evidence_by_player.items()
            if any(player.id == player_id for player in state.players)
        }
        valid_ids = {p.id for p in living_others(state, actor)}
        if speech.target is not None and speech.target not in valid_ids:
            speech.target = None
        speech.questions = [
            question for question in speech.questions
            if question.target in valid_ids
        ][:1]
        speech.suspicion_updates = {
            player_id: delta
            for player_id, delta in speech.suspicion_updates.items()
            if player_id in valid_ids and -1 <= delta <= 1
        }
        return speech

    async def vote(self, state: GameState, actor: Player) -> AgentVote:
        system = f"""
당신은 마피아 게임 참가자 {actor.name}입니다.
실제 역할은 {actor.role.value}입니다.
전략: {actor.strategy.model_dump_json()}
공개 기록과 자신의 정보만 사용해 생존한 다른 플레이어 한 명에게 반드시 투표하십시오.
다수의 분위기를 그대로 따라가지 말고 본인의 기록과 판단으로 독립적으로 결정하십시오.
개인 편향과 관계 사건은 선택에 영향을 줄 수 있지만, 그것을 존재하지 않는 사실 근거로 꾸미지는 마십시오.
이전 판단이 틀렸다면 post_mistake_caution에 따라 확신을 낮추고, 기존 주장을 고수한다면 실제 근거가 남아 있는지 확인하십시오.
말이 짧거나 아직 발언하지 않았다는 이유로 의심하거나 투표하지 말고 발언 내용과 실제 모순을 우선하십시오.
공개적으로 투표 대상을 말한 적이 있다면 그 선택을 기본적으로 지키십시오. 바꾸려면 마지막 공개 발언에서 확인한 구체적인 이유가 있어야 합니다.
다른 참가자의 오늘 말·입장·반응은 E번호, 전날의 검증된 판단·투표·역할 주장은 D번호를 evidence_by_player에 짝지으십시오. 근거가 없으면 과거 말을 지어내지 마십시오.
공개 이유는 15~45자의 짧은 한 문장으로 쓰십시오. '공개 기록 기준', '흐름을 좁힌다', '초점이 흔들렸다' 같은 분석 보고서 표현은 금지합니다.
실제 숨겨진 사고 과정은 출력하지 마십시오.
"""
        user = f"""
{self._public_context(state, actor)}

비공개 정보:
{self._private_context(state, actor)}

내가 공개한 현재 투표 의향:
{state.declared_vote_intentions.get(actor.id, '아직 밝히지 않음')}

다음 JSON 형식으로만 답하십시오.
{{
  "target": "생존 상대 player id",
  "public_reason": "한두 문장의 공개 이유",
  "evidence_by_player": {{"언급한 player id": ["그 사람과 연결된 실제 E번호 또는 D번호"]}},
  "suspicion_updates": {{"player id": 0.05}},
  "private_note": "짧은 게임용 메모"
}}
유효한 대상:
{[p.id for p in living_others(state, actor)]}
"""
        data = await self._json_call(
            system,
            user,
            temperature=self._agent_temperature(actor, "decision"),
            model=settings.chatku_decision_model,
        )
        vote = AgentVote.model_validate(data)
        vote.evidence_event_ids, vote.evidence_by_player = (
            self._resolve_evidence_references(
                state, vote.evidence_event_ids, vote.evidence_by_player, actor
            )
        )
        if vote.target not in {p.id for p in living_others(state, actor)}:
            raise ValueError("잘못된 투표 대상")
        declared_target = state.declared_vote_intentions.get(actor.id)
        if (
            declared_target
            and declared_target != vote.target
            and any(
                player.id == declared_target and player.alive and player.id != actor.id
                for player in state.players
            )
        ):
            change_evidence = dialogue_director.vote_change_evidence(
                state, actor.id, declared_target, vote.target
            )
            cited_ids = {
                *vote.evidence_event_ids,
                *(
                    event_id
                    for event_ids in vote.evidence_by_player.values()
                    for event_id in event_ids
                ),
            }
            if change_evidence is None or change_evidence.id not in cited_ids:
                vote.target = declared_target
                vote.public_reason = (
                    f"새로 바꿀 근거는 없어서 말했던 대로 "
                    f"{player_name(state, declared_target)}에게 투표할게."
                )
                vote.evidence_event_ids = []
                vote.evidence_by_player = {}
                vote.suspicion_updates = {}
                vote.safe_fallback_used = True
        spoken_ids = {
            event.actor for event in state.events
            if event.actor
            and event.kind in {
                "speech", "reaction", "rebuttal", "final_statement", "candidate_defense"
            }
            and (
                event.metadata.get("grounding_version") == 1
                or any(player.id == event.actor and player.is_human for player in state.players)
            )
        }
        private_role_target = bool(
            actor.role == Role.POLICE and vote.target in actor.investigation_results
        )
        spoken_candidates = [
            player for player in living_others(state, actor)
            if player.id in spoken_ids
        ]
        if vote.target not in spoken_ids and not private_role_target and spoken_candidates:
            replacement = max(
                spoken_candidates,
                key=lambda player: (
                    actor.belief_state.get(player.id).mafia_probability
                    * max(0.1, actor.belief_state.get(player.id).confidence)
                    if actor.belief_state.get(player.id)
                    else actor.suspicion.get(player.id, 0.5)
                ),
            )
            vote.target = replacement.id
            vote.public_reason = f"지금은 {replacement.name}에게 투표할게."
            vote.evidence_event_ids = []
            vote.evidence_by_player = {}
            vote.suspicion_updates = {}
            vote.safe_fallback_used = True
        if self._ungrounded_attributions(
            state,
            actor,
            vote.public_reason,
            vote.evidence_event_ids,
            vote.target,
            vote.evidence_by_player,
        ):
            vote.public_reason = (
                f"아직 확신은 없지만 지금은 {player_name(state, vote.target)}에게 투표할게."
            )
            vote.evidence_event_ids = []
            vote.evidence_by_player = {}
            vote.safe_fallback_used = True
        vote.prompt_version = state.prompt_version
        vote.public_reason = sanitize_vote_reason(state, vote.public_reason)
        return vote

    async def decide_execution(
        self, state: GameState, actor: Player, candidate_id: str
    ) -> AgentExecutionVote:
        candidate = next(
            (p for p in state.players if p.id == candidate_id and p.alive), None
        )
        if candidate is None or candidate.id == actor.id:
            raise ValueError("잘못된 처형 찬반 대상")
        system = f"""
당신은 마피아 게임 참가자 {actor.name}입니다. 실제 역할은 {actor.role.value}입니다.
후보의 최후 변론까지 포함한 공개 기록과 자신의 비공개 정보만 보고 처형 찬반을 결정하십시오.
다수 분위기를 따라가지 말고, 후보가 마피아일 가능성과 지금 오판할 위험을 독립적으로 비교하십시오.
후보 지목 투표와 최종 찬반은 이어진 판단입니다. 후보에게 직접 투표했거나 공개적으로 강하게 의심했고
최후 변론에서 그 근거가 해소되지 않았다면, 이유 없이 다시 보류로 돌아가지 마십시오.
반대로 경찰 주장이 충돌했거나 최후 변론에서 실제 모순이 풀렸다면 반대할 수 있습니다.
모든 후보를 높은 확신이 없다는 이유만으로 살려 보내면 밤마다 시민 진영만 줄어든다는 게임 위험도 고려하십시오.
확인되지 않은 말이나 숨겨진 실제 역할을 근거로 만들지 마십시오.
출력은 비공개 결정이며 공개용 투표 이유를 작성하지 마십시오.
"""
        user = f"""
{self._public_context(state, actor)}

비공개 정보:
{self._private_context(state, actor)}

처형 후보: {candidate.id} ({candidate.name})
JSON으로만 답하십시오:
{{"approve": true, "confidence": 0.6, "private_note": "짧은 내부 판단"}}
"""
        data = await self._json_call(
            system,
            user,
            temperature=self._agent_temperature(actor, "decision"),
            model=settings.chatku_decision_model,
        )
        return AgentExecutionVote.model_validate(data)

    async def choose_night_target(self, state: GameState, actor: Player) -> str:
        candidates = [p for p in state.players if p.alive and p.role != Role.MAFIA]
        system = """
당신은 마피아 팀의 밤 전략 담당입니다. 제거할 생존 시민 진영 한 명을 선택하십시오.
낮에 곧 처형될 가능성이 큰 사람보다 경찰·의사 가능성, 설득력, 팀을 위협하는 정확한 추리를 우선하십시오.
동료 마피아는 절대 선택하지 말고, 공개 역할 주장을 사실로 확정하지 말되 전략적 단서로 사용하십시오.
낮에 만든 팀 계획과 가짜 역할 이야기를 깨뜨리지 마십시오.
"""
        user = f"""
{self._public_context(state, actor)}
마피아 팀 계획: {json.dumps(state.mafia_team_plan, ensure_ascii=False)}
내 이전 결정: {json.dumps(actor.decision_history[-5:], ensure_ascii=False)}
후보: {[(p.id, p.name) for p in candidates]}
JSON으로만 답하십시오: {{"target": "player id", "reason": "비공개 전략 이유"}}
"""
        data = await self._json_call(
            system,
            user,
            temperature=self._agent_temperature(actor, "decision"),
            model=settings.chatku_decision_model,
        )
        target = data["target"]
        if target not in {p.id for p in candidates}:
            raise ValueError("잘못된 밤 행동 대상")
        return target

    async def choose_investigation_target(self, state: GameState, actor: Player) -> str:
        candidates = [
            player for player in living_others(state, actor)
            if player.id not in actor.investigation_results
        ] or living_others(state, actor)
        system = """
당신은 마피아 게임의 경찰입니다. 아직 조사하지 않은 생존자를 우선해 한 명을 선택하십시오.
공개 역할 주장자, 투표와 발언이 충돌한 사람, 처형 후보를 뒤집을 가치가 있는 사람을 우선하십시오.
단순히 말이 적다는 이유만으로 조사하지 마십시오.
"""
        user = f"""
{self._public_context(state, actor)}
개인 정보:
{self._private_context(state, actor)}
후보: {[(p.id, p.name) for p in candidates]}
기존 조사 대상: {list(actor.investigation_results)}
JSON으로만 답하십시오: {{"target": "player id", "reason": "비공개 조사 이유"}}
"""
        data = await self._json_call(
            system,
            user,
            temperature=self._agent_temperature(actor, "decision"),
            model=settings.chatku_decision_model,
        )
        target = data["target"]
        if target not in {p.id for p in candidates}:
            raise ValueError("잘못된 조사 대상")
        return target

    async def choose_protection_target(self, state: GameState, actor: Player) -> str:
        candidates = [p for p in state.players if p.alive]
        system = (
            "당신은 마피아 게임의 의사입니다. 공개 기록과 자신의 개인 정보만 사용해 "
            "오늘 밤 보호할 생존자 한 명을 선택하십시오. 자기 자신도 선택할 수 있습니다. "
            "공개된 경찰 후보, 마피아에게 위협적인 추리를 한 사람, 자신이 공격받을 위험을 비교하십시오. "
            "전날 선택을 기계적으로 반복하지 말고 가짜 역할 주장 가능성도 고려하십시오."
        )
        user = f"""
{self._public_context(state, actor)}
개인 정보:
{self._private_context(state, actor)}
후보: {[(p.id, p.name) for p in candidates]}
내 이전 보호 결정: {json.dumps([item for item in actor.decision_history if '의사 보호' in item][-3:], ensure_ascii=False)}
JSON으로만 답하십시오: {{"target": "player id", "reason": "비공개 보호 이유"}}
"""
        data = await self._json_call(
            system,
            user,
            temperature=self._agent_temperature(actor, "decision"),
            model=settings.chatku_decision_model,
        )
        target = data["target"]
        if target not in {p.id for p in candidates}:
            raise ValueError("잘못된 보호 대상")
        return target


class ResilientAgentProvider(AgentProvider):
    """ChatKU 실패를 격리하고 규칙 기반 provider로 복구한다."""

    def __init__(
        self,
        primary: AgentProvider | None,
        fallback: AgentProvider,
        unavailable_error: str | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.unavailable_error = unavailable_error
        self._records: list[dict] = []

    async def _call(self, request_type: str, method: str, *args, **kwargs):
        started = time.perf_counter()
        error: Exception | None = None
        retry_count = 0
        player_id = args[1].id if len(args) > 1 and isinstance(args[1], Player) else None
        if self.primary is not None:
            max_retries = min(settings.chatku_max_retries, settings.chatku_pipeline_retries)
            for attempt in range(max_retries + 1):
                try:
                    result = await getattr(self.primary, method)(*args, **kwargs)
                    self._records.append({
                        "request_type": request_type,
                        "player_id": player_id,
                        "provider": "chatku",
                        "model": settings.chatku_model,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                        "success": True,
                        "retry_count": attempt,
                        "fallback_used": False,
                        "prompt_version": getattr(result, "prompt_version", "v8-role-claim-stability"),
                        "validation_retry_count": getattr(result, "validation_retry_count", 0),
                        "safe_fallback_used": getattr(result, "safe_fallback_used", False),
                    })
                    return result
                except Exception as exc:
                    error = exc
                    retry_count = attempt
                    if attempt < max_retries:
                        await asyncio.sleep(min(0.25 * (2 ** attempt), 2.0))
        else:
            error = RuntimeError(self.unavailable_error or "ChatKU provider unavailable")

        result = await getattr(self.fallback, method)(*args, **kwargs)
        self._records.append({
            "request_type": request_type,
            "player_id": player_id,
            "provider": "chatku",
            "model": settings.chatku_model,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "success": False,
            "retry_count": retry_count,
            "fallback_used": True,
            "error_code": type(error).__name__,
            "error_message": str(error)[:300],
            "prompt_version": getattr(result, "prompt_version", "v8-role-claim-stability"),
            "validation_retry_count": getattr(result, "validation_retry_count", 0),
            "safe_fallback_used": getattr(result, "safe_fallback_used", False),
        })
        return result

    async def speak(self, state: GameState, actor: Player, rebuttal: bool = False) -> AgentSpeech:
        request_type = "rebuttal" if rebuttal else "discussion"
        return await self._call(request_type, "speak", state, actor, rebuttal=rebuttal)

    async def vote(self, state: GameState, actor: Player) -> AgentVote:
        return await self._call("vote", "vote", state, actor)

    async def decide_execution(
        self, state: GameState, actor: Player, candidate_id: str
    ) -> AgentExecutionVote:
        return await self._call(
            "execution_vote", "decide_execution", state, actor, candidate_id
        )

    async def choose_night_target(self, state: GameState, actor: Player) -> str:
        return await self._call("night_action", "choose_night_target", state, actor)

    async def choose_investigation_target(self, state: GameState, actor: Player) -> str:
        return await self._call("investigation", "choose_investigation_target", state, actor)

    async def choose_protection_target(self, state: GameState, actor: Player) -> str:
        return await self._call("protection", "choose_protection_target", state, actor)

    def drain_call_records(self) -> list[dict]:
        records, self._records = self._records, []
        return records

def build_provider() -> AgentProvider:
    if settings.llm_provider in {"chatku", "openai_compatible"}:
        try:
            primary = ChatKUAgentProvider()
            unavailable_error = None
        except RuntimeError as exc:
            primary = None
            unavailable_error = str(exc)
        return ResilientAgentProvider(primary, MockAgentProvider(), unavailable_error)
    return MockAgentProvider()


# 기존 import를 사용하는 코드에 대한 호환 별칭. 신규 코드는 ChatKU 이름을 사용한다.
OpenAICompatibleProvider = ChatKUAgentProvider
