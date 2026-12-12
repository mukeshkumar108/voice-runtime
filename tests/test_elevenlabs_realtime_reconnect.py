"""Regression tests for ElevenLabs realtime STT authentication and reconnect replay."""

from queue import Queue
from unittest.mock import Mock
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from speech_to_speech.pipeline.events import ResponseFailedEvent
from speech_to_speech.pipeline.messages import Transcription, VADAudio
from speech_to_speech.STT import elevenlabs_realtime_stt_handler as handler_module
from speech_to_speech.STT.elevenlabs_realtime_stt_handler import (
    ElevenLabsRealtimeSTTHandler,
    RealtimeSTTConnectionError,
    _TranscriptResult,
)


def test_setup_rejects_api_key_id_with_actionable_error():
    handler = object.__new__(ElevenLabsRealtimeSTTHandler)

    with pytest.raises(ValueError, match="API key secret.*not an API key ID"):
        handler.setup(api_key="a" * 64)


def test_connection_uses_server_side_api_key_auth(monkeypatch):
    handler = object.__new__(ElevenLabsRealtimeSTTHandler)
    handler.api_key = "sk_test_secret"
    handler.model_id = "scribe_v2_realtime"
    handler.audio_format = "pcm_16000"
    handler.language_code = "en"
    handler.open_timeout_s = 10.0
    handler._ws = None
    handler._session_id = None
    connection = Mock()
    connect_mock = Mock(return_value=connection)
    monkeypatch.setattr(handler_module, "connect", connect_mock)
    handler._recv_json = Mock(return_value={"message_type": "session_started", "session_id": "sess_test"})

    handler._ensure_connection()

    uri = connect_mock.call_args.args[0]
    query = parse_qs(urlparse(uri).query)
    assert query["model_id"] == ["scribe_v2_realtime"]
    assert query["audio_format"] == ["pcm_16000"]
    assert query["commit_strategy"] == ["manual"]
    assert "token" not in query
    assert connect_mock.call_args.kwargs["additional_headers"] == {"xi-api-key": "sk_test_secret"}


def test_auth_failure_is_reported_to_realtime_client():
    handler = object.__new__(ElevenLabsRealtimeSTTHandler)
    handler._current_turn_id = None
    handler._current_turn_revision = None
    handler._last_sent_samples = 0
    handler._ws = None
    handler._session_id = None
    handler.sample_rate = 16_000
    handler.model_id = "scribe_v2_realtime"
    handler.language_code = "en"
    handler.text_output_queue = Queue()
    handler.should_listen = None
    handler.minimum_average_logprob = -0.7
    handler.minimum_word_logprob = -1.5
    handler._ensure_connection = Mock(side_effect=RuntimeError("You must be authenticated to use this endpoint."))

    outputs = list(
        handler.process(
            VADAudio(audio=np.ones(1_600, dtype=np.int16), mode="final", turn_id="turn_auth", turn_revision=0)
        )
    )

    assert outputs == []
    event = handler.text_output_queue.get_nowait()
    assert isinstance(event, ResponseFailedEvent)
    assert event.stage == "transcription"
    assert event.turn_id == "turn_auth"


def test_connection_drop_replays_full_accumulated_turn_once():
    handler = object.__new__(ElevenLabsRealtimeSTTHandler)
    handler._current_turn_id = None
    handler._current_turn_revision = None
    handler._last_sent_samples = 0
    handler._ws = None
    handler._session_id = None
    handler.sample_rate = 16_000
    handler.model_id = "scribe_v2_realtime"
    handler.language_code = "en"
    handler.text_output_queue = None
    handler.should_listen = None
    handler.minimum_average_logprob = -0.7
    handler.minimum_word_logprob = -1.5
    handler._ensure_connection = Mock(
        side_effect=[RealtimeSTTConnectionError("received 1000 (OK)"), None]
    )
    handler._disconnect = Mock()
    sent_deltas: list[np.ndarray] = []
    handler._send_audio_and_collect_partials = Mock(
        side_effect=lambda delta: sent_deltas.append(delta.copy()) or []
    )
    handler._commit_and_wait_for_transcript = Mock(return_value=_TranscriptResult(text="I am still here."))
    audio = np.ones(16_000, dtype=np.int16)

    outputs = list(
        handler.process(
            VADAudio(
                audio=audio,
                mode="final",
                turn_id="turn_1",
                turn_revision=0,
            )
        )
    )

    assert handler._ensure_connection.call_count == 2
    handler._disconnect.assert_called_once()
    assert len(sent_deltas) == 1
    assert np.array_equal(sent_deltas[0], audio)
    assert len(outputs) == 1
    assert isinstance(outputs[0], Transcription)
    assert outputs[0].text == "I am still here."


def test_timestamp_payload_produces_conservative_uncertainty_signal():
    handler = object.__new__(ElevenLabsRealtimeSTTHandler)
    handler.minimum_average_logprob = -0.7
    handler.minimum_word_logprob = -1.5

    result = handler._transcript_result(
        {
            "message_type": "committed_transcript_with_timestamps",
            "text": "Tool call into YouTube.",
            "language_code": "en",
            "words": [
                {"type": "word", "text": "Tool", "logprob": -0.1},
                {"type": "spacing", "text": " "},
                {"type": "word", "text": "YouTube", "logprob": -2.0},
            ],
        }
    )

    assert result.average_logprob == -1.05
    assert result.minimum_logprob == -2.0
    assert handler._uncertainty_reason(result) == "low_average_word_logprob"
