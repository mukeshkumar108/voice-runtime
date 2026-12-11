"""Which Companion Runtime speaks for a call, and what the product host may add about the person. Light: no audio stack needed."""
import json

from speech_to_speech import call_identity


def test_a_companion_with_its_own_runtime_is_routed_there_and_the_key_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv(call_identity.BRAINS_ENV, json.dumps({"coco": {"url": "http://coco-runtime:8080/", "key_env": "TEST_COCO_KEY"}}))
    monkeypatch.setenv("TEST_COCO_KEY", "s3cret")
    assert call_identity.brain_for("coco") == ("http://coco-runtime:8080", {"X-Companion-Runtime-Key": "s3cret"})
    assert call_identity.brain_for("sophie") is None and call_identity.brain_for("") is None
    monkeypatch.setenv(call_identity.BRAINS_ENV, "not json")
    assert call_identity.brain_for("coco") is None


def test_what_the_host_vouches_for_never_replaces_what_voice_sets():
    extra = call_identity._valid_trusted_extra({"child": {"age_band": "adult"}, "allowance": {"balance": 0}, "user_id": "someone-else", "medium": "text", "session_routing": {"x": 1}})
    assert extra == {"child": {"age_band": "adult"}, "allowance": {"balance": 0}}
    assert call_identity._valid_trusted_extra("nope") == {} and call_identity._valid_trusted_extra({"big": "x" * 9000}) == {}
