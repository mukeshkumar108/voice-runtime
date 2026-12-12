"""Conservative intent classification for speech over assistant playback.

VAD only identifies acoustic activity.  This module decides whether a usable
transcript clearly asks to interrupt; ambiguous input deliberately continues
the current response.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from enum import Enum
from time import perf_counter

import httpx

logger = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_MODEL = "~typesafe/jev-latest"

# Intentionally small and anchored: this is only the unmistakable fast path.
_EXPLICIT_INTERRUPTION = re.compile(
    r"^\s*(?:(?:no|actually)[,\s]+)?(?:"
    r"stop(?:\s+(?:talking|speaking|there|please))?"
    r"|wait(?:\s+(?:a\s+moment|a\s+second|one\s+second|please))?"
    r"|hold\s+on"
    r"|hang\s+on"
    r"|one\s+sec(?:ond)?"
    r"|let\s+me\s+stop\s+you(?:\s+there)?"
    r"|can\s+i\s+stop\s+you(?:\s+there)?"
    r")\b",
    re.IGNORECASE,
)


class InterruptionDecision(str, Enum):
    INTERRUPT = "INTERRUPT"
    CONTINUE = "CONTINUE"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class Classification:
    decision: InterruptionDecision
    reason: str
    latency_ms: int
    probability: float | None = None


def explicit_interruption(transcript: str) -> bool:
    return bool(_EXPLICIT_INTERRUPTION.search(transcript))


class InterruptionIntentClassifier:
    """Small transport classifier; it never invokes Companion Runtime."""

    def __init__(self) -> None:
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.endpoint = os.getenv("VOICE_INTERRUPTION_CLASSIFIER_ENDPOINT", DEFAULT_ENDPOINT)
        self.model = os.getenv("VOICE_INTERRUPTION_CLASSIFIER_MODEL", DEFAULT_MODEL)
        self.timeout_s = float(os.getenv("VOICE_INTERRUPTION_CLASSIFIER_TIMEOUT_S", "1.5"))
        self.interrupt_threshold = float(os.getenv("VOICE_INTERRUPTION_THRESHOLD", "0.80"))
        self.continue_threshold = float(os.getenv("VOICE_CONTINUE_THRESHOLD", "0.35"))

    def classify(self, transcript: str) -> Classification:
        started = perf_counter()
        if explicit_interruption(transcript):
            return Classification(InterruptionDecision.INTERRUPT, "explicit_phrase", 0, 1.0)
        if not transcript.strip():
            return Classification(InterruptionDecision.CONTINUE, "no_usable_transcript", 0, 0.0)
        if not self.api_key:
            return Classification(InterruptionDecision.UNCERTAIN, "classifier_unavailable", 0)

        question = (
            "Is the microphone speaker clearly trying to interrupt, stop, correct, or redirect the assistant "
            "that is currently speaking? Brief acknowledgements/backchannels (such as yeah, mm-hm, okay), "
            "laughter, coughs, ambient speech, and words that merely echo the assistant are NO. "
            "Only answer YES when interruption intent is semantically clear; ambiguity is NO."
        )
        try:
            response = httpx.post(
                self.endpoint,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "state": f"Microphone transcript while assistant is speaking: {transcript[:1200]}",
                    "questions": {"interrupt": {"type": "noul", "instructions": question}},
                },
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            raw = response.json().get("answers", {}).get("interrupt", {}).get("noul")
            if not isinstance(raw, (int, float)):
                raise ValueError("decision response omitted numeric answers.interrupt.noul")
            probability = max(0.0, min(1.0, float(raw)))
            if probability >= self.interrupt_threshold:
                decision = InterruptionDecision.INTERRUPT
            elif probability <= self.continue_threshold:
                decision = InterruptionDecision.CONTINUE
            else:
                decision = InterruptionDecision.UNCERTAIN
            return Classification(
                decision,
                "semantic_classifier",
                round((perf_counter() - started) * 1000),
                probability,
            )
        except Exception as exc:
            logger.warning("Interruption classifier unavailable: %s", type(exc).__name__)
            return Classification(
                InterruptionDecision.UNCERTAIN,
                "classifier_error",
                round((perf_counter() - started) * 1000),
            )
