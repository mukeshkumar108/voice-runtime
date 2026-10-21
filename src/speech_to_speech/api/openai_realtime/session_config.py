"""Per-connection session context, resolved server to server.

A client connects with a short-lived token issued by the product backend. The token is not
interpreted here: it is exchanged, together with a shared service key, for the session's
identity and product context. Voice carries the result into each TurnInput and never reads
meaning from it (docs/VOICE_RUNTIME_CONTRACT.md: voice reports, the brain interprets).
"""

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

CONFIG_URL_ENV = "VOICE_SESSION_CONFIG_URL"
CONFIG_KEY_ENV = "VOICE_SESSION_CONFIG_KEY"
REQUIRE_TOKEN_ENV = "VOICE_REQUIRE_SESSION_TOKEN"

_REQUIRED = ("user_id", "companion_id", "timezone")


def session_token_required() -> bool:
    return os.getenv(REQUIRE_TOKEN_ENV, "").strip().lower() in {"1", "true", "yes"}


def session_config_enabled() -> bool:
    return bool(os.getenv(CONFIG_URL_ENV, "").strip() and os.getenv(CONFIG_KEY_ENV, "").strip())


def _validate(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    ctx: dict[str, Any] = {}
    for key in _REQUIRED:
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        ctx[key] = value
    constitution = payload.get("constitution")
    if constitution is not None:
        if not isinstance(constitution, str):
            return None
        ctx["constitution"] = constitution
    session_id = payload.get("session_id")
    if isinstance(session_id, str) and session_id:
        ctx["session_id"] = session_id
    return ctx


async def fetch_session_context(
    token: str,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any] | None:
    """Exchange a connect token for session context. None means reject the connection."""
    url = os.getenv(CONFIG_URL_ENV, "").strip()
    key = os.getenv(CONFIG_KEY_ENV, "").strip()
    if not url or not key:
        logger.error("Session token presented but %s/%s are not configured", CONFIG_URL_ENV, CONFIG_KEY_ENV)
        return None
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        response = await http.post(url, json={"token": token}, headers={"x-voice-service-key": key})
        if response.status_code != 200:
            logger.warning("Session config rejected token (status %s)", response.status_code)
            return None
        # b_attic returns camelCase; accept either spelling without interpreting anything else.
        raw = response.json()
        return _validate(
            {
                "user_id": raw.get("userId", raw.get("user_id")),
                "companion_id": raw.get("companionId", raw.get("companion_id")),
                "timezone": raw.get("timezone"),
                "constitution": raw.get("constitution"),
                "session_id": raw.get("sessionId", raw.get("session_id")),
            }
        )
    except Exception as exc:
        logger.warning("Session config fetch failed: %s", exc)
        return None
    finally:
        if owns_client:
            await http.aclose()
