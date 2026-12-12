"""Certificate passwords sent to clinic rooms must not reach tool output, the
message cache or the activity log when a room is read again."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from core.integrations._chatwork_cache import MessageCache
from core.integrations._chatwork_client import ChatworkClient
from core.integrations._chatwork_redact import MASK, redact_body, redact_message, redact_messages

SECRET = "abcd12345"
PASSWORD_POST = (
    f"[To:1]山田様\n証明書のパスワードをお送りします。\n\nパスワード: {SECRET}\n\nよろしくお願いいたします。"
)


def test_redact_body_masks_only_the_value() -> None:
    out = redact_body(PASSWORD_POST)
    assert SECRET not in out
    assert f"パスワード: {MASK}" in out
    assert out.replace(MASK, SECRET) == PASSWORD_POST


def test_redact_body_shapes() -> None:
    assert redact_body(f"パスワードは「{SECRET}」です") == f"パスワードは「{MASK}」です"
    assert redact_body(f"パスワード\n{SECRET}") == f"パスワード\n{MASK}"
    assert redact_body(f"パスワード: {SECRET} / パスワード: wxyz67890") == f"パスワード: {MASK} / パスワード: {MASK}"
    # Not the certificate password shape: left alone.
    for text in (
        "パスワードは別のメッセージでお送りします",
        "ID: abcd12345",
        "パスワード: ABCD12345",
        "パスワード: abc12345",
        "パスワードを入れ直してください。患者 00123 の件",
    ):
        assert redact_body(text) == text
    assert redact_body("") == ""
    assert redact_body(None) == ""


def test_redact_message_copies_only_when_changed() -> None:
    plain = {"message_id": "1", "body": "こんにちは"}
    assert redact_message(plain) is plain
    masked = redact_message({"message_id": "2", "body": PASSWORD_POST, "send_time": 1})
    assert SECRET not in masked["body"] and masked["message_id"] == "2" and masked["send_time"] == 1
    assert redact_message(None) is None
    assert redact_messages(None) is None


def test_client_masks_messages_from_the_api() -> None:
    client = ChatworkClient(api_token="test-cw-token")
    with patch.object(client, "get", return_value=[{"message_id": "1", "body": PASSWORD_POST}]):
        assert SECRET not in client.get_messages("100", force=True)[0]["body"]
    with patch.object(client, "get", return_value={"message_id": "1", "body": PASSWORD_POST}):
        assert SECRET not in client.get_message("100", "1")["body"]
    with patch.object(client, "get", return_value=None):  # 204: no new messages
        assert client.get_messages("100") is None


def _raw_count(cache: MessageCache) -> int:
    return cache.conn.execute("SELECT COUNT(*) FROM messages WHERE body LIKE ?", (f"%{SECRET}%",)).fetchone()[0]


def test_cache_never_stores_the_value(tmp_path: Path) -> None:
    cache = MessageCache(tmp_path / "messages.db")
    cache.upsert_messages(
        "100",
        [
            {
                "message_id": "1",
                "body": PASSWORD_POST,
                "send_time": 1_700_000_000,
                "account": {"account_id": 9, "name": "support"},
            }
        ],
    )
    assert _raw_count(cache) == 0
    assert cache.get_recent("100")[0]["body"] == redact_body(PASSWORD_POST)


def test_cache_masks_rows_written_before_the_fix(tmp_path: Path) -> None:
    cache = MessageCache(tmp_path / "messages.db")
    cache.upsert_rooms([{"room_id": 100, "name": "院の部屋", "type": "direct"}])
    cache.conn.execute(
        "INSERT INTO messages (message_id, room_id, account_id, account_name, body, send_time, send_time_jst)"
        " VALUES ('1', '100', '9', 'support', ?, 1700000000, '2023-11-15 07:13:20')",
        (f"[To:5]{PASSWORD_POST}",),
    )
    cache.conn.commit()
    assert _raw_count(cache) == 1
    assert all(SECRET not in m["body"] for m in cache.get_recent("100"))
    assert all(SECRET not in m["body"] for m in cache.search("パスワード"))
    assert cache.find_mentions("5") and all(SECRET not in m["body"] for m in cache.find_mentions("5"))
    assert all(SECRET not in m["body"] for m in cache.find_unreplied("5"))
