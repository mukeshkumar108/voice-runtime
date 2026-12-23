"""LLM backend that delegates every turn to companion-runtime.

The brain owns the system prompt, Honcho/Cortex memory, tool execution and
model selection. Voice only sends the transcript (+ bounded chat history) and
streams back the brain's ``text_delta`` events into the normal TTS path.

``POST /v1/turns/stream`` contract: ``docs/streaming-protocol-v1.md`` in
companion-runtime. Deltas are provisional; the terminal ``completed`` event
carries the canonical ``assistant_message`` which is written back to voice
history so the next turn's ``canonical_history`` stays complete.

Voice owns failure *announcement*, never failure *content*: on transport-level
brain failure (unreachable, timeout, provider stream broke) it speaks a fixed
retry prompt. On semantic failure (denied, cancelled, stale) it stays silent.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from time import monotonic
from typing import Any, Optional

import httpx
from openai.types.realtime.realtime_conversation_item_assistant_message import (
    Content as AssistantContent,
)

from speech_to_speech import call_identity
from speech_to_speech.analysis import session_report, voice_features
from speech_to_speech.LLM.base_openai_compatible_language_model import (
    AssistantMessage,
    BaseOpenAICompatibleHandler,
    ProviderEvent,
    TextDelta,
    Usage,
)
from speech_to_speech.LLM.chat import Chat
from speech_to_speech.LLM.compaction_prompt import CompactGenerateFn
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.handler_types import LLMIn, LLMOut
from speech_to_speech.pipeline.messages import EndOfResponse, LLMResponseChunk
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker

logger = logging.getLogger(__name__)

# Spoken only when the brain never produced a usable response. Fixed wording:
# voice must not invent conversational content on the brain's behalf.
FALLBACK_TEXT = "Sorry, I lost that for a second. Could you say it again?"

# Brain error codes that mean "no usable response exists" (transport/system).
# Everything else (CapabilityDenied, TURN_CANCELLED, STALE_ATTEMPT, unknown)
# stays silent: either the brain made a decision or a newer attempt owns it.
TRANSPORT_FAILURE_CODES = frozenset(
    {
        "TRANSPORT",  # voice-side HTTP/connection failure, set in _request
        "TURN_TIMEOUT",
        "STREAM_EXECUTION_ERROR",
        "PROVIDER_STREAM_ERROR",
    }
)


def is_transport_failure(error_code: str | None) -> bool:
    """Whether a brain failure should produce the spoken retry prompt."""
    return error_code in TRANSPORT_FAILURE_CODES


class CompanionRuntimeModelHandler(BaseOpenAICompatibleHandler):
    """Streams answers from companion-runtime instead of calling an LLM directly."""

    # ── setup ─────────────────────────────────────────────────────────────

    def setup(
        self,
        base_url: str = "http://127.0.0.1:8080",
        api_key: Optional[str] = None,
        companion_id: str = "sophie",
        conversation_id: Optional[str] = None,
        selected_model_id: Optional[str] = None,
        timeout_s: float = 120.0,
        user_id: str = "local-user",
        timezone: str = "Europe/London",
        stream: bool = True,
        stream_batch_sentences: int = 1,
        cancel_scope: CancelScope | None = None,
        speculative_turns: SpeculativeTurnTracker | None = None,
        gen_kwargs: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> None:
        self.cancel_scope = cancel_scope
        self.speculative_turns = speculative_turns
        self.stream = stream
        self.stream_batch_sentences = max(1, stream_batch_sentences)
        self.enable_lang_prompt = False
        self.gen_kwargs = dict(gen_kwargs or {})
        self.fallback_model_name = None
        self.base_url = (base_url or "http://127.0.0.1:8080").rstrip("/")
        self.companion_id = companion_id
        # Fallback only: realtime requests carry their connection's
        # conversation_id (stashed per-turn in process()); local/socket modes
        # have no connection concept and share this instance-level id.
        self.conversation_id = conversation_id or f"conv_voice_{uuid.uuid4().hex[:12]}"
        self.selected_model_id = selected_model_id
        self.request_timeout_s = float(timeout_s)
        self.request_timeout = httpx.Timeout(self.request_timeout_s, connect=10.0)
        self.user_id = user_id
        self.timezone = timezone
        headers = {"X-Companion-Runtime-Key": api_key} if api_key else {}
        self.client = httpx.Client(timeout=self.request_timeout, headers=headers)
        self.compactor = None
        # Per-turn request state, written in process() on this handler's
        # pipeline thread and consumed by _serialize/_iter_* for that turn.
        self._req_conversation_id: str = self.conversation_id
        self._req_reliability: dict[str, Any] | None = None
        self._req_user_text: str = ""
        self._pending_brain_turn: tuple[str, str] | None = None
        self._last_brain_error_code: str | None = None
        self._turn_started_at: float = 0.0
        self._request_sent_at: float = 0.0
        self._first_delta_logged = False
        self.warmup()

    def warmup(self) -> None:
        logger.info(f"Warming up {self.__class__.__name__} at {self.base_url}")
        try:
            response = self.client.get(f"{self.base_url}/health", timeout=5.0)
            response.raise_for_status()
        except Exception as exc:
            raise RuntimeError(
                f"companion-runtime is not reachable at {self.base_url}/health: {exc}. "
                "Start it first (uvicorn runtime_api.main:app --port 8080)."
            ) from exc
        logger.info(f"{self.__class__.__name__}: brain reachable")

    # ── per-turn orchestration ────────────────────────────────────────────

    def process(self, request: LLMIn) -> Iterator[LLMOut]:
        """Stash request-scoped brain fields, then run the shared pipeline.

        Also: propagate barge-in cancellation to the brain, and inject the
        fixed spoken retry prompt when the brain fails at the transport level.
        """
        self._req_conversation_id = request.conversation_id or self.conversation_id
        self._note_voice_turn(self._req_conversation_id, request.turn_id)
        self._req_reliability = self._reliability_from_uncertainty(request.transcript_uncertainty)
        self._pending_brain_turn = None
        self._last_brain_error_code = None
        self._turn_started_at = monotonic()
        self._first_delta_logged = False
        gen = self.cancel_scope.generation if self.cancel_scope else None
        for out in super().process(request):
            if (
                isinstance(out, EndOfResponse)
                and out.error
                and not self._generation_is_stale(gen)
                and self._turn_output_allowed(request.turn_id, request.turn_revision)
                and is_transport_failure(self._last_brain_error_code)
            ):
                logger.info("Brain transport failure (%s); speaking retry prompt", self._last_brain_error_code)
                yield self._fallback_chunk(request, gen)
            yield out
            self._maybe_cancel_brain_turn(gen)
        self._maybe_cancel_brain_turn(gen)

    # ── prompt ownership ──────────────────────────────────────────────────
    # The brain builds the system prompt server-side. Voice must not inject
    # its own instructions, Sophie compiler output, or lang prompt.

    def _apply_config(self, chat: Chat, runtime_config: Any, instructions: Optional[str], wants_audio: bool = True) -> None:
        return

    def _build_compaction_generate_fn(self) -> CompactGenerateFn:
        def _disabled(system: str, user: str) -> str:
            raise RuntimeError("History compaction via the brain is not wired yet; Chat evicts synchronously.")

        return _disabled

    # ── TurnInput serialisation ───────────────────────────────────────────

    @staticmethod
    def _reliability_from_uncertainty(uncertainty: str | None) -> dict[str, Any]:
        """Map the STT uncertainty overlay to the brain's reliability contract."""
        if not uncertainty:
            return {"source": "voice_stream", "status": "reliable", "confidence": 1.0}
        return {
            "source": "voice_stream",
            "status": "uncertain",
            "confidence": 0.6,
            "reason": uncertainty[:500],
        }

    @staticmethod
    def _history_from_chat(chat: Chat) -> tuple[list[dict[str, Any]], str]:
        """Split voice chat into (prior history, latest user text).

        The trailing user message is the current turn; everything before it
        becomes the brain's ``canonical_history``.
        """
        messages = [m for m in chat.to_transformers_chat() if m.get("role") in ("user", "assistant")]
        texts = [(m.get("role"), CompanionRuntimeModelHandler._words(m.get("content"))) for m in messages]
        latest_user = next((text for role, text in reversed(texts) if role == "user"), "")
        prior = texts[:-1] if texts and texts[-1][0] == "user" else texts
        history = [
            {"id": f"hist_{i}", "role": role, "content": text}
            for i, (role, text) in enumerate(prior)
            if text.strip()
        ]
        return history, latest_user

    @staticmethod
    def _words(content: Any) -> str:
        """The text of a chat entry; one that carries pictures is a list of parts."""
        if isinstance(content, list):
            return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "input_text").strip()
        return str(content or "")

    @staticmethod
    def _shared_urls(chat: Chat) -> list[str]:
        """Files sent with the current (latest) user message."""
        for message in reversed(chat.to_transformers_chat()):
            if message.get("role") == "user":
                content = message.get("content")
                return [p["image_url"] for p in content if isinstance(p, dict) and p.get("type") == "input_image" and p.get("image_url")] if isinstance(content, list) else []
        return []

    def _brain(self, companion_id: str | None) -> tuple[str, dict[str, str]]:
        """Where this companion's turns go: its own Companion Runtime if VOICE_BRAINS names one, else the one this handler started with."""
        found = call_identity.brain_for(companion_id or "") if companion_id else None
        return found if found is not None else (self.base_url, {})

    def _call_identity(self) -> "call_identity.CallIdentity | None":
        return call_identity.REGISTRY.get(self._req_conversation_id)

    def _serialize(self, active_chat: Chat) -> dict[str, Any]:
        history, latest_user = self._history_from_chat(active_chat)
        turn_id = f"voice_{uuid.uuid4().hex[:12]}"
        conversation_id = self._req_conversation_id
        identity = self._call_identity()
        self._req_user_text = latest_user
        self._req_files = self._shared_urls(active_chat)
        self._partial = ""
        files = call_identity.resolve_files(identity, self._req_files) if identity is not None and self._req_files else []
        if files:
            identity.shared[latest_user] = files
        # This call's own transcript (before the product chat's earlier history
        # is prepended), kept to hand to the brain when the call ends.
        self._episode = {
            "conversation_id": conversation_id,
            "user_id": identity.user_id if identity is not None else self.user_id,
            "companion_id": identity.companion_id if identity is not None else self.companion_id,
            # The connection's identity is released when the socket closes, which can be before on_session_end
            # runs; keep what the end-of-call report needs.
            "report_ctx": ({"host": identity.host or call_identity.host_base_url(), "token": identity.token,
                            "timezone": identity.timezone, "started_epoch": identity.started_epoch, "flow": identity.flow}
                           if identity is not None else None),
            "messages": [*history, *([{"id": f"hist_{len(history)}", "role": "user", "content": latest_user}]
                                     if latest_user.strip() else [])],
        }
        self._pending_brain_turn = (turn_id, conversation_id)
        self._request_sent_at = monotonic()
        user_id, timezone, companion_id = self.user_id, self.timezone, self.companion_id
        trusted: dict[str, Any] = {"user_id": user_id, "timezone": timezone}
        if identity is not None:
            # The chat's own history precedes this call's spoken turns; the
            # previous Runtime state is carried verbatim so Cortex is not
            # rehydrated on every spoken turn.
            # A message that came with files keeps them, so the next question about "that photo" can still see it.
            history = [{**h, "parts": [{"type": "text", "text": h["content"]}, *identity.shared[h["content"]]]} if h["role"] == "user" and h["content"] in identity.shared else h for h in history]
            history = (identity.history + history)[-40:]
            user_id, timezone, companion_id = identity.user_id, identity.timezone, identity.companion_id
            trusted = {
                "user_id": user_id,
                "timezone": timezone,
                "session_routing": identity.session_routing,
                "entry_context": {"chronology": {
                    # A call is its own sitting: new on its first turn, same after.
                    "temporalSession": "new" if identity.turns_sent == 0 else "same",
                    "sessionStartedAt": identity.started_at_iso,
                    "firstContactToday": False,
                }},
                "medium": "voice",
            }
            trusted = {**identity.trusted_extra, **trusted}          # the host's facts about the person; what voice sets itself wins
        logger.info(
            "Brain turn start turn=%s conv=%s history=%d reliability=%s",
            turn_id,
            conversation_id,
            len(history),
            (self._req_reliability or {}).get("status"),
        )
        payload: dict[str, Any] = {
            "contract_version": "v1",
            "turn_id": turn_id,
            "conversation_id": conversation_id,
            "companion_id": companion_id,
            "selected_model_id": (identity.selected_model_id if identity is not None and identity.selected_model_id else self.selected_model_id),
            "current_sanitized_message": latest_user,
            "message_parts": [*([{"type": "text", "text": latest_user}] if latest_user.strip() else []), *files],
            "canonical_history": history,
            "trusted_user_context": trusted,
            "transcript_reliability": self._req_reliability,
            "medium": "voice",
        }
        if identity is not None and identity.application_context:
            # Product-owned context from the host, carried verbatim (never read by voice).
            payload["application_context"] = identity.application_context
        return payload

    def _build_optional_kwargs(self, req_tools: Any, req_tool_choice: Any) -> dict[str, Any]:
        # Tools execute inside the brain. Voice never forwards client tools.
        return {}

    # ── episode end ───────────────────────────────────────────────────────
    # A call never has a "next turn" in its own conversation, so the brain's
    # sitting-boundary consolidation can't fire for it. Voice owns the
    # connection lifecycle and the transcript, so it tells the brain when the
    # conversation is over; the brain decides what that means (consolidation).

    def _note_assistant(self, text: str) -> None:
        episode = getattr(self, "_episode", None)
        if episode is not None:
            episode["messages"].append(
                {"id": f"hist_{len(episode['messages'])}", "role": "assistant", "content": text})

    def _note_voice_turn(self, conversation_id: str, turn_id: str | None) -> None:
        if turn_id and voice_features.enabled():
            self.__dict__.setdefault("_voice_turns", {}).setdefault(conversation_id, []).append(turn_id)

    def _log_voice_features(self, episode: dict[str, Any] | None) -> dict[str, Any] | None:
        """One log line of numbers for the finished call (no audio). Bloom calls only. Returns the session summary."""
        try:
            if not episode or not voice_features.enabled():
                return None
            turn_ids = self.__dict__.get("_voice_turns", {}).pop(episode["conversation_id"], [])
            if episode.get("companion_id") != "bloom":
                return None
            utterances = voice_features.take(turn_ids)
            if not utterances:
                return None
            summary = voice_features.summarize(utterances)
            logger.info("voice-features %s", json.dumps({
                "conversation_id": episode["conversation_id"], "user_id": episode.get("user_id"),
                "summary": summary, "utterances": utterances}, separators=(",", ":")))
            return summary
        except Exception:  # noqa: BLE001
            logger.warning("voice features log failed", exc_info=True)
            return None

    def _start_session_report(self, episode: dict[str, Any] | None, voice: dict[str, Any] | None) -> None:
        """After a Bloom call: analyse the transcript in the background and post the report to the host."""
        try:
            if not episode or episode.get("companion_id") != "bloom" or not session_report.enabled():
                return
            ctx = episode.get("report_ctx")
            if not ctx or not ctx.get("host"):
                return
            try:
                from datetime import datetime
                from zoneinfo import ZoneInfo
                local_date = datetime.now(ZoneInfo(ctx["timezone"])).strftime("%Y-%m-%d")
            except Exception:  # noqa: BLE001
                local_date = time.strftime("%Y-%m-%d", time.gmtime())
            session_report.start(
                host=ctx["host"], token=ctx["token"], conversation_id=episode["conversation_id"],
                messages=list(episode.get("messages") or []), voice=voice,
                duration_s=int(time.time() - ctx["started_epoch"]),
                local_date=local_date, flow=ctx.get("flow") or None)
        except Exception:  # noqa: BLE001
            logger.warning("session report start failed", exc_info=True)

    def on_session_end(self) -> None:
        episode, self._episode = getattr(self, "_episode", None), None
        voice_summary = self._log_voice_features(episode)
        self._start_session_report(episode, voice_summary)
        if not episode or len(episode["messages"]) < 2:
            return
        try:
            base, headers = self._brain(episode.get("companion_id"))
            response = self.client.post(
                f"{base}/v1/conversations/{episode['conversation_id']}/end",
                headers=headers,
                json={"user_id": episode["user_id"], "companion_id": episode["companion_id"],
                      "canonical_history": episode["messages"], "reason": "voice_session_end"},
                timeout=10.0,
            )
            response.raise_for_status()
            logger.info("Episode end sent conv=%s messages=%d", episode["conversation_id"], len(episode["messages"]))
        except Exception as exc:  # never affects the call; consolidation is best-effort
            logger.warning("Episode end failed conv=%s: %s", episode["conversation_id"], exc)

    # ── brain cancellation (barge-in) ─────────────────────────────────────

    def _maybe_cancel_brain_turn(self, gen: int | None) -> None:
        """Cancel the in-flight brain turn if the local generation went stale."""
        pending = self._pending_brain_turn
        if pending is None or not self._generation_is_stale(gen):
            return
        turn_id, conversation_id = pending
        self._pending_brain_turn = None
        self._cancel_brain_turn(turn_id, conversation_id)
        # Talked over while she was still answering: what was asked, and what she had said, still belong in the chat.
        identity = call_identity.REGISTRY.get(conversation_id)
        partial = getattr(self, "_partial", "").strip()
        if identity is not None and partial:
            self._note_assistant(partial)
            call_identity.report_completed_turn(
                identity, turn_id=turn_id, user_text=self._req_user_text, assistant_text=f"{partial}…", next_session_state=None,
                reliability_status=str((self._req_reliability or {}).get("status", "reliable")), attachments=getattr(self, "_req_files", None) or None)

    def _cancel_brain_turn(self, turn_id: str, conversation_id: str) -> None:
        try:
            identity = call_identity.REGISTRY.get(conversation_id)
            base, headers = self._brain(identity.companion_id if identity is not None else None)
            response = self.client.post(
                f"{base}/v1/turns/{turn_id}/cancel",
                headers=headers,
                params={"conversation_id": conversation_id},
                timeout=5.0,
            )
            response.raise_for_status()
            logger.info("Cancelled brain turn turn=%s", turn_id)
        except Exception as exc:
            logger.warning("Brain turn cancel failed turn=%s: %s", turn_id, exc)

    # ── spoken fallback (transport failure only) ──────────────────────────

    def _fallback_chunk(self, request: LLMIn, gen: int | None) -> LLMResponseChunk:
        return LLMResponseChunk(
            text=FALLBACK_TEXT,
            language_code=request.language_code,
            runtime_config=request.runtime_config,
            response=request.response,
            turn_id=request.turn_id,
            turn_revision=request.turn_revision,
            speech_stopped_at_s=request.speech_stopped_at_s,
            cancel_generation=gen,
        )

    # ── transport ─────────────────────────────────────────────────────────

    def _request(self, api_input: dict[str, Any], optional_kwargs: dict[str, Any]) -> Any:
        try:
            base, brain_headers = self._brain(api_input.get("companion_id"))
            if self.stream:
                request = self.client.build_request(
                    "POST",
                    f"{base}/v1/turns/stream",
                    json=api_input,
                    headers={"Accept": "text/event-stream", **brain_headers},
                )
                response = self.client.send(request, stream=True)
                if response.status_code >= 400:
                    body = response.read().decode(errors="replace")
                    response.close()
                    raise RuntimeError(f"companion-runtime stream rejected ({response.status_code}): {body[:500]}")
                return response
            response = self.client.post(f"{base}/v1/turns", json=api_input, headers=brain_headers)
            response.raise_for_status()
            return response.json()
        except Exception:
            # Unreachable brain, timeout, or HTTP rejection: no usable
            # response exists, so the retry prompt may speak for it.
            self._last_brain_error_code = "TRANSPORT"
            raise

    def _iter_stream_events(self, api_response: httpx.Response) -> Iterator[ProviderEvent]:
        event_name: str | None = None
        try:
            for line in api_response.iter_lines():
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[len("event:") :].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                try:
                    data = json.loads(line[len("data:") :].strip())
                except json.JSONDecodeError:
                    logger.warning("Ignoring undecodable SSE data line")
                    event_name = None
                    continue
                if event_name == "text_delta" and data.get("delta"):
                    if not self._first_delta_logged:
                        self._first_delta_logged = True
                        logger.info(
                            "Brain first delta after %.0fms",
                            (monotonic() - self._request_sent_at) * 1000,
                        )
                    self._partial = getattr(self, "_partial", "") + data["delta"]
                    yield TextDelta(text=data["delta"])
                elif event_name == "completed":
                    result = data.get("result", {})
                    text = (result.get("assistant_message") or "").strip()
                    if text:
                        yield AssistantMessage(content=[AssistantContent(type="output_text", text=text)])
                    metadata = result.get("execution_metadata", {}) or {}
                    self._carry_runtime_state(text, metadata)
                    input_tokens = int(metadata.get("input_tokens", 0) or 0)
                    output_tokens = int(metadata.get("output_tokens", 0) or 0)
                    if input_tokens or output_tokens:
                        yield Usage(input_tokens=input_tokens, output_tokens=output_tokens)
                    self._pending_brain_turn = None
                    logger.info(
                        "Brain turn completed after %.0fms",
                        (monotonic() - self._request_sent_at) * 1000,
                    )
                    return
                elif event_name == "error":
                    error = data.get("error", {})
                    code = str(error.get("error_code", "unknown"))
                    self._last_brain_error_code = code
                    self._pending_brain_turn = None
                    raise RuntimeError(f"companion-runtime turn failed ({code}): {error.get('message', '')}")
                event_name = None
        finally:
            try:
                api_response.close()
            except Exception:
                pass

    def _carry_runtime_state(self, assistant_text: str, metadata: dict[str, Any]) -> None:
        """Keep the Runtime's opaque next_session_state for the next spoken turn
        and hand the completed turn back to the product as ordinary history."""
        self._note_assistant(assistant_text)
        identity = self._call_identity()
        if identity is None:
            return
        state = metadata.get("next_session_state")
        if isinstance(state, dict):
            identity.session_routing = state
        identity.turns_sent += 1
        turn = self._pending_brain_turn
        call_identity.report_completed_turn(
            identity,
            turn_id=turn[0] if turn else f"voice_{uuid.uuid4().hex[:12]}",
            user_text=self._req_user_text,
            assistant_text=assistant_text,
            next_session_state=state if isinstance(state, dict) else None,
            reliability_status=str((self._req_reliability or {}).get("status", "reliable")),
            cards=metadata.get("cards") if isinstance(metadata.get("cards"), list) else None,
            attachments=getattr(self, "_req_files", None) or None,
        )

    def _iter_response_events(self, payload: dict[str, Any]) -> Iterator[ProviderEvent]:
        if payload.get("status") in ("failed", "cancelled") or "error_code" in payload:
            code = str(payload.get("error_code", "unknown"))
            self._last_brain_error_code = code
            raise RuntimeError(f"companion-runtime turn failed ({code}): {payload.get('message', '')}")
        text = (payload.get("assistant_message") or "").strip()
        if text:
            self._carry_runtime_state(text, payload.get("execution_metadata", {}) or {})
            yield TextDelta(text=text)
            yield AssistantMessage(content=[AssistantContent(type="output_text", text=text)])
