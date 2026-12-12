from unittest.mock import Mock, patch

from speech_to_speech.turn_taking.interruption_intent import (
    InterruptionDecision,
    InterruptionIntentClassifier,
    explicit_interruption,
)


def test_explicit_fast_path_is_small_but_handles_clear_variants():
    assert explicit_interruption("stop")
    assert explicit_interruption("No, wait, that's not what I meant")
    assert explicit_interruption("actually can I stop you there")
    assert not explicit_interruption("yeah")
    assert not explicit_interruption("coming up")
    assert not explicit_interruption("I waited yesterday")


def test_missing_classifier_defaults_to_uncertain(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = InterruptionIntentClassifier().classify("That is not what I meant")
    assert result.decision is InterruptionDecision.UNCERTAIN


@patch("speech_to_speech.turn_taking.interruption_intent.httpx.post")
def test_semantic_classifier_distinguishes_interrupt_and_backchannel(post: Mock, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    response = Mock()
    response.raise_for_status.return_value = None
    post.return_value = response
    classifier = InterruptionIntentClassifier()

    response.json.return_value = {"answers": {"interrupt": {"noul": 0.93}}}
    assert classifier.classify("You are misunderstanding me").decision is InterruptionDecision.INTERRUPT

    response.json.return_value = {"answers": {"interrupt": {"noul": 0.08}}}
    assert classifier.classify("mm-hm").decision is InterruptionDecision.CONTINUE

    response.json.return_value = {"answers": {"interrupt": {"noul": 0.55}}}
    assert classifier.classify("well").decision is InterruptionDecision.UNCERTAIN
