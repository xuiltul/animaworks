from __future__ import annotations

# AnimaWorks - Digital Anima Framework
# Copyright (C) 2026 AnimaWorks Authors
# SPDX-License-Identifier: Apache-2.0

"""Webhook endpoints for external messaging platform integration.

Receives push notifications from Slack and Chatwork, verifies signatures,
maps channels to Anima names, and delivers messages to Anima inboxes.
"""

import base64
import hashlib
import hmac
import json
import logging
import os
import time
from pathlib import Path

from dotenv import dotenv_values
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from core.config.models import load_config
from core.credentials import get_credential
from core.i18n import t
from core.integrations._base import ToolConfigError
from core.integrations._chatwork_redact import redact_body
from core.messaging.messenger import Messenger
from core.paths import get_data_dir

logger = logging.getLogger("animaworks.webhooks")

_slack_bot_user_ids: dict[str, str] = {}


def _github_webhook_secret() -> str | None:
    """Read the GitHub webhook secret from the repository environment."""
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "").strip()
    if secret:
        return secret
    env_path = Path(__file__).resolve().parents[2] / ".env"
    value = dotenv_values(env_path).get("GITHUB_WEBHOOK_SECRET")
    return str(value).strip() if value else None


def _verify_github_signature(body: bytes, signature: str, secret: str) -> bool:
    """Verify GitHub's ``X-Hub-Signature-256`` HMAC."""
    expected = (
        "sha256="
        + hmac.new(
            secret.encode("utf-8"),
            body,
            hashlib.sha256,
        ).hexdigest()
    )
    return hmac.compare_digest(expected, signature)


def create_webhooks_router() -> APIRouter:
    """Create the webhooks API router."""
    router = APIRouter(prefix="/webhooks", tags=["webhooks"])

    # ── Slack ──────────────────────────────────────────────

    def _verify_slack_signature(
        body: bytes,
        timestamp: str,
        signature: str,
        signing_secret: str | None = None,
    ) -> bool:
        """Verify Slack request signature using signing secret."""
        if signing_secret is None:
            try:
                signing_secret = get_credential(
                    "slack_signing",
                    "slack_webhook",
                    env_var="SLACK_SIGNING_SECRET",
                )
            except ToolConfigError:
                logger.error("SLACK_SIGNING_SECRET not configured")
                return False

        # Reject requests older than 5 minutes (replay attack prevention)
        try:
            if abs(time.time() - int(timestamp)) > 300:
                logger.warning("Slack request timestamp too old: %s", timestamp)
                return False
        except (ValueError, TypeError):
            return False

        sig_basestring = f"v0:{timestamp}:{body.decode('utf-8')}"
        expected = (
            "v0="
            + hmac.new(
                signing_secret.encode("utf-8"),
                sig_basestring.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
        )
        return hmac.compare_digest(expected, signature)

    def _resolve_per_anima_signing_secret(anima_name: str) -> str | None:
        """Resolve per-Anima signing secret from vault/shared credentials."""
        from core.credentials import _lookup_shared_credentials, _lookup_vault_credential

        key = f"SLACK_SIGNING_SECRET__{anima_name}"
        secret = _lookup_vault_credential(key)
        if secret:
            return secret
        return _lookup_shared_credentials(key)

    @router.post("/slack/events")
    async def slack_events(request: Request) -> dict:
        """Handle Slack Event Subscriptions.

        Supports:
        - URL verification challenge (initial setup)
        - message events → Anima inbox delivery
        """
        body = await request.body()
        data = json.loads(body)

        # Challenge response for Slack URL verification (no signature check)
        if data.get("type") == "url_verification":
            return {"challenge": data.get("challenge", "")}

        signature = request.headers.get("X-Slack-Signature", "")
        timestamp = request.headers.get("X-Slack-Request-Timestamp", "")

        config = load_config()
        slack_config = config.external_messaging.slack

        api_app_id = data.get("api_app_id", "")
        anima_from_app = slack_config.app_id_mapping.get(api_app_id) if api_app_id else None

        if anima_from_app:
            per_secret = _resolve_per_anima_signing_secret(anima_from_app)
            if not _verify_slack_signature(body, timestamp, signature, per_secret):
                raise HTTPException(status_code=400, detail="Invalid signature")
        else:
            if not _verify_slack_signature(body, timestamp, signature):
                raise HTTPException(status_code=400, detail="Invalid signature")

        if not slack_config.enabled:
            logger.debug("Slack webhook received but external_messaging.slack is disabled")
            return {"ok": True}

        # Process message events
        event = data.get("event", {})
        if event.get("type") == "message" and "subtype" not in event:
            channel_id = event.get("channel", "")
            if anima_from_app:
                anima_name = anima_from_app
            else:
                anima_name = slack_config.resolve_anima(channel_id)

            text = event.get("text", "")
            user_id = event.get("user", "")
            message_ts = event.get("ts", "")
            thread_ts = event.get("thread_ts", "")

            # Resolve bot token early (needed for both reply routing and thread context)
            cache_key = anima_from_app or "__shared__"
            bot_user_id = _slack_bot_user_ids.get(cache_key, "")
            _token: str | None = None
            if not bot_user_id and api_app_id:
                try:
                    from slack_sdk.web.async_client import AsyncWebClient

                    if anima_from_app:
                        from server.gateways.slack_socket import SlackSocketModeManager

                        _token = SlackSocketModeManager._get_per_anima_credential(
                            "SLACK_BOT_TOKEN",
                            anima_from_app,
                        )
                    if not _token:
                        _token = get_credential("slack", "slack_webhook", env_var="SLACK_BOT_TOKEN")
                    client = AsyncWebClient(token=_token)
                    resp = await client.auth_test()
                    bot_user_id = resp.get("user_id", "") or ""
                    if bot_user_id:
                        _slack_bot_user_ids[cache_key] = bot_user_id
                except Exception:
                    logger.debug("Failed to resolve bot user ID for webhook", exc_info=True)

            # Resolve token if not yet resolved (for thread context / reply routing)
            if _token is None:
                if anima_from_app:
                    from server.gateways.slack_socket import SlackSocketModeManager

                    _token = SlackSocketModeManager._get_per_anima_credential(
                        "SLACK_BOT_TOKEN",
                        anima_from_app,
                    )
                if not _token:
                    try:
                        _token = get_credential("slack", "slack_webhook", env_var="SLACK_BOT_TOKEN")
                    except Exception:
                        _token = ""

            # Thread-reply routing for call_human notifications
            try:
                from core.notification.reply_routing import route_thread_reply

                if await route_thread_reply(event, get_data_dir() / "shared", slack_token=_token or ""):
                    return {"ok": True}
            except Exception:
                logger.debug("Reply routing lookup failed", exc_info=True)

            if not anima_name:
                logger.warning("No anima mapping for Slack channel %s and no default_anima", channel_id)
                return {"ok": True}

            import asyncio

            from core.notification.slack_names import resolve_slack_mentions
            from server.gateways.slack_socket import (
                _build_slack_annotation,
                _detect_external_addressees,
                _detect_mention_intent,
                _detect_slack_intent,
                _fetch_thread_context,
                _load_alias_user_ids,
                _resolve_channel_name,
            )

            alias_ids = _load_alias_user_ids()
            mention_intent = _detect_mention_intent(text, bot_user_id, alias_ids)

            raw_text = text
            bot_uid_set = set(_slack_bot_user_ids.values())
            ext_addressees = await asyncio.to_thread(
                _detect_external_addressees,
                raw_text,
                bot_uid_set,
                alias_ids,
                _token or "",
            )
            ch_name = await asyncio.to_thread(_resolve_channel_name, _token or "", channel_id)

            if thread_ts:
                ctx = await asyncio.to_thread(_fetch_thread_context, _token or "", channel_id, thread_ts)
                if ctx:
                    text = ctx + text

            text = await asyncio.to_thread(resolve_slack_mentions, text, _token or "")
            has_mention = bool(mention_intent)
            annotation = _build_slack_annotation(
                channel_id,
                has_mention,
                channel_name=ch_name,
                external_addressees=ext_addressees,
            )
            text = annotation + text
            intent = mention_intent or _detect_slack_intent(text, channel_id, bot_user_id) or "observe"

            shared_dir = get_data_dir() / "shared"
            messenger = Messenger(shared_dir, anima_name)
            message = messenger.receive_external(
                content=text,
                source="slack",
                source_message_id=message_ts,
                external_user_id=user_id,
                external_channel_id=channel_id,
                external_thread_ts=thread_ts,
                intent=intent,
            )
            if message is not None:
                try:
                    from core.hub.timeline_human import record_human, resolve_person

                    person = resolve_person(via="slack", external_user_id=user_id)
                    if person:
                        record_human(
                            person=person,
                            anima=anima_name,
                            text=raw_text,
                            via="slack",
                            ref=str(getattr(message, "id", "") or "") or None,
                        )
                except Exception:
                    logger.warning("Failed to record Slack webhook message on the timeline", exc_info=True)
            logger.info(
                "Slack message delivered: channel=%s user=%s -> anima=%s (intent=%s)",
                channel_id,
                user_id,
                anima_name,
                intent or "none",
            )

        return {"ok": True}

    # ── Chatwork ───────────────────────────────────────────

    def _verify_chatwork_signature(body: bytes, signature: str) -> bool:
        """Verify Chatwork webhook signature using HMAC-SHA256.

        Chatwork signs the request body with HMAC-SHA256 using the
        Base64-decoded webhook token as the secret key.  The signature
        in the header is the Base64-encoded HMAC digest.
        """
        try:
            token = get_credential(
                "chatwork_webhook",
                "chatwork_webhook",
                env_var="CHATWORK_WEBHOOK_TOKEN",
            )
        except ToolConfigError:
            logger.error("CHATWORK_WEBHOOK_TOKEN not configured")
            return False

        secret_key = base64.b64decode(token)
        expected = base64.b64encode(
            hmac.new(secret_key, body, hashlib.sha256).digest(),
        ).decode("utf-8")
        return hmac.compare_digest(expected, signature)

    @router.post("/chatwork")
    async def chatwork_webhook(request: Request) -> dict:
        """Handle Chatwork Webhook notifications.

        Supports message_created events → Anima inbox delivery.
        """
        body = await request.body()

        # Signature verification (HMAC-SHA256)
        signature = request.headers.get("X-ChatWorkWebhookSignature", "")
        if not _verify_chatwork_signature(body, signature):
            raise HTTPException(status_code=400, detail="Invalid signature")

        data = json.loads(body)

        # Check if external messaging is enabled for Chatwork
        config = load_config()
        cw_config = config.external_messaging.chatwork
        if not cw_config.enabled:
            logger.debug("Chatwork webhook received but external_messaging.chatwork is disabled")
            return {"ok": True}

        # Process message_created events
        webhook_event = data.get("webhook_event", {})
        if data.get("webhook_event_type") == "message_created":
            room_id = str(webhook_event.get("room_id", ""))
            anima_name = cw_config.anima_mapping.get(room_id)
            if not anima_name:
                logger.warning("No anima mapping for Chatwork room %s", room_id)
                return {"ok": True}

            body_text = redact_body(webhook_event.get("body", ""))
            account = webhook_event.get("account", {})
            account_id = str(account.get("account_id", ""))
            message_id = str(webhook_event.get("message_id", ""))

            shared_dir = get_data_dir() / "shared"
            messenger = Messenger(shared_dir, anima_name)
            messenger.receive_external(
                content=body_text,
                source="chatwork",
                source_message_id=message_id,
                external_user_id=account_id,
                external_channel_id=room_id,
            )
            logger.info(
                "Chatwork message delivered: room=%s account=%s -> anima=%s",
                room_id,
                account_id,
                anima_name,
            )

        return {"ok": True}

    # ── GitHub ─────────────────────────────────────────────

    @router.post("/github")
    async def github_webhook(request: Request) -> dict:
        """Authenticate and enqueue a GitHub webhook event."""
        body = await request.body()

        # Signature verification deliberately precedes JSON parsing, event
        # routing, ping handling, and manager lookup.
        secret = _github_webhook_secret()
        if secret is None:
            raise HTTPException(status_code=503, detail="GitHub webhook not configured")
        signature = request.headers.get("X-Hub-Signature-256", "")
        if not _verify_github_signature(body, signature, secret):
            raise HTTPException(status_code=401, detail="Invalid signature")

        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON") from None
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="Invalid JSON")

        event = request.headers.get("X-GitHub-Event", "")
        if event == "ping":
            return {"ok": True}

        manager = getattr(request.app.state, "github_gateway_manager", None)
        if manager is not None:
            manager.dispatch_event(event, data)
        return {"ok": True}

    # ── Zoom RTMS ──────────────────────────────────────────

    def _zoom_secret_token() -> str | None:
        """Resolve the Zoom webhook secret token."""
        try:
            return get_credential(
                "zoom",
                "zoom_webhook",
                env_var="ZOOM_SECRET_TOKEN",
            )
        except ToolConfigError:
            logger.error("ZOOM_SECRET_TOKEN not configured")
            return None

    def _verify_zoom_signature(body: bytes, timestamp: str, signature: str, secret_token: str) -> bool:
        """Verify a Zoom webhook signature.

        Zoom signs each request as ``v0={HMAC-SHA256(secret_token,
        "v0:{timestamp}:{body}")}`` using the ``x-zm-request-timestamp``
        header.  Requests older than 5 minutes are rejected (replay
        prevention), matching the Slack verification path.
        """
        try:
            if abs(time.time() - int(timestamp)) > 300:
                logger.warning("Zoom request timestamp too old: %s", timestamp)
                return False
        except (ValueError, TypeError):
            return False

        message = f"v0:{timestamp}:{body.decode('utf-8')}"
        expected = (
            "v0="
            + hmac.new(
                secret_token.encode("utf-8"),
                message.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
        )
        return hmac.compare_digest(expected, signature)

    @router.get("/zoom/oauth-callback")
    async def zoom_oauth_callback() -> HTMLResponse:
        """Landing page for the Zoom OAuth redirect.

        Zoom requires a reachable HTTPS redirect URL to activate a
        Marketplace app.  RTMS itself never uses OAuth tokens (webhook +
        HMAC handshake only), so this endpoint just confirms completion
        to the user; the ``code`` query parameter is intentionally unused.
        """
        return HTMLResponse(
            "<!doctype html><html lang='ja'><meta charset='utf-8'>"
            "<title>AnimaWorks</title>"
            "<body style='font-family:sans-serif;text-align:center;margin-top:20vh'>"
            f"<h2>{t('zoom.oauth_complete_title')}</h2>"
            f"<p>{t('zoom.oauth_complete_body')}</p></body></html>"
        )

    @router.post("/zoom")
    async def zoom_webhook(request: Request) -> dict:
        """Handle Zoom RTMS webhook notifications.

        Supports:
        - ``endpoint.url_validation`` challenge (initial setup)
        - ``meeting.rtms_started`` / ``meeting.rtms_stopped`` → RTMS manager
        """
        body = await request.body()
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON") from None

        event = data.get("event", "")
        payload = data.get("payload", {}) or {}

        secret_token = _zoom_secret_token()
        if secret_token is None:
            raise HTTPException(status_code=503, detail="Zoom not configured")

        # Verify the signature FIRST for every event, including the URL
        # validation challenge.  Zoom signs validation requests too, and
        # answering the challenge without verification would turn this
        # endpoint into a signing oracle (an attacker could submit
        # plainToken="v0:{ts}:{body}" to mint a valid x-zm-signature).
        signature = request.headers.get("x-zm-signature", "")
        timestamp = request.headers.get("x-zm-request-timestamp", "")
        if not _verify_zoom_signature(body, timestamp, signature, secret_token):
            raise HTTPException(status_code=401, detail="Invalid signature")

        # URL validation challenge — respond with an HMAC of the plainToken.
        if event == "endpoint.url_validation":
            plain_token = str(payload.get("plainToken", ""))
            encrypted_token = hmac.new(
                secret_token.encode("utf-8"),
                plain_token.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            return {"plainToken": plain_token, "encryptedToken": encrypted_token}

        manager = getattr(request.app.state, "zoom_gateway_manager", None)
        if manager is None:
            logger.debug("Zoom webhook received but RTMS manager is not running")
            return {"ok": True}

        obj = payload.get("object", {}) or {}
        if event == "meeting.rtms_started":
            await manager.handle_rtms_started(obj)
        elif event == "meeting.rtms_stopped":
            await manager.handle_rtms_stopped(obj)

        return {"ok": True}

    return router
