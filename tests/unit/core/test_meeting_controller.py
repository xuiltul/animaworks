"""Offline checks for the deployed meeting controller. Never contact a Zoom room or a real anima."""

import json
import runpy
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "deploy/meeting/anima-meeting"
MONDAY = datetime.fromisoformat("2026-12-21T11:00:00+09:00")
RULE = dict(anima="alice", weekday=1, start="11:00", title="Weekly", url="https://example.zoom.us/j/123?pwd=test")


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANIMAWORKS_DATA_DIR", str(tmp_path))
    m = runpy.run_path(str(SCRIPT))["cmd_tick"].__globals__
    m.update(
        STATE=tmp_path,
        SCHEDULE=tmp_path / "schedule.json",
        CONFIG=tmp_path / "config.json",
        known_anima=lambda name: name == "alice",
        time=Mock(),
        move_zoom_settings=Mock(return_value=True),
    )
    (tmp_path / "weekly.json").write_text(json.dumps({"test": RULE}))
    return m


def test_weekly_window_and_cancel(controller):
    m = controller

    def tick(at):
        m["sync_weekly"](m["load_schedule"](), at)
        return m["load_schedule"]()

    assert not tick(MONDAY - timedelta(minutes=31))
    assert not tick(MONDAY + timedelta(days=1))
    assert not tick(MONDAY + timedelta(minutes=30))
    assert len(tick(MONDAY - timedelta(minutes=30))) == 1
    assert tick(MONDAY)[0]["start"] == MONDAY.isoformat()
    m["cmd_unschedule"]("1")
    assert not tick(MONDAY + timedelta(minutes=1))
    assert len(tick(MONDAY + timedelta(days=7))) == 1


@pytest.mark.parametrize("state", ["", "joined", "skipped"])
def test_existing_moved_meeting_wins(controller, state):
    m = controller
    items = [
        dict(
            id=3,
            anima="alice",
            state=state,
            url="https://zoom.us/j/123?pwd=changed",
            start=(MONDAY - timedelta(minutes=5)).isoformat(),
        )
    ]
    m["save_schedule"](items)
    m["sync_weekly"](items, MONDAY)
    assert len(items) == 1
    assert items[0]["id"] == 3


def test_retry_and_reject_bad_host(controller, tmp_path):
    m = controller
    config = tmp_path / "weekly.json"
    config.write_text(json.dumps({"test": dict(RULE, url="https://fakezoom.us/j/123")}))
    m["sync_weekly"]([], MONDAY)
    assert not m["load_schedule"]()
    config.write_text(json.dumps({"test": RULE}))
    save = m["save_schedule"]
    m["save_schedule"] = Mock(side_effect=PermissionError)
    m["sync_weekly"]([], MONDAY)
    assert not m["load_schedule"]()
    m["save_schedule"] = save
    m["sync_weekly"]([], MONDAY)
    assert len(m["load_schedule"]()) == 1


@pytest.mark.parametrize("success", [True, False])
def test_audio_requires_readback_after_last_attempt(controller, success):
    m = controller
    speaker, mic = m["AUDIO_BOXES"]

    def pair(out, inp):
        return {speaker[0][0]: out, mic[0][0]: inp}

    wrong = pair("Speakers", mic[1])
    changed = pair(speaker[1], speaker[1])
    correct = pair(speaker[1], mic[1])
    m["audio_boxes"] = Mock(side_effect=[wrong, wrong, changed, changed, correct if success else changed])
    m["control"] = Mock(return_value={"pressed": True, "_status": 200})
    m["dismiss_notices"] = Mock()
    assert m["ensure_audio"]() is success
    m["move_zoom_settings"].assert_called_once()
    assert m["audio_boxes"].call_count == 5
    assert any(c.args[1].startswith("/close-window") for c in m["control"].call_args_list)


def test_tick_dispatches_only_when_due(controller):
    m = controller
    clock = Mock(wraps=datetime)
    clock.now = Mock()
    join = Mock()
    m.update(
        datetime=clock,
        control=Mock(return_value={"_status": 200, "meeting": False}),
        why_cannot_join=lambda: None,
        cmd_join=join,
        body_names=lambda: ["mac"],
    )
    for minutes, expected in [(30, 0), (5, 0), (2, 1), (1, 1)]:
        clock.now.return_value.astimezone.return_value = MONDAY - timedelta(minutes=minutes)
        m["cmd_tick"]()
        assert join.call_count == expected
    join.assert_called_once_with("alice", RULE["url"], "Weekly")


def test_correct_audio_does_not_move_settings(controller):
    m = controller
    m["audio_boxes"] = lambda: {names[0]: device for names, device in m["AUDIO_BOXES"]}
    m["control"] = Mock(return_value={"pressed": True})
    assert m["ensure_audio"]()
    m["move_zoom_settings"].assert_not_called()


@pytest.mark.parametrize(
    "tunnel,rc,container,restart",
    [(False, 0, b"abc", False), (True, 0, b"abc", False), (True, 255, b"", False), (False, 0, b"", True)],
)
def test_live_face_recovery(controller, tmp_path, tunnel, rc, container, restart):
    m = controller
    m.update(
        VM={"name": "guest"},
        UB={},
        FACE_STATE=tmp_path / "face.json",
        CURRENT=tmp_path / "current.json",
        face_conf=lambda: {"host": "gpu"},
        face_tunnel_pids=lambda: [42] if tunnel else [],
        start_face_tunnel=Mock(return_value=43),
        face_up=Mock(),
        face_ssh=Mock(return_value=Mock(returncode=rc, stdout=container)),
    )
    m["time"].time.return_value = 5000
    m["FACE_STATE"].write_text(json.dumps(dict(anima="alice", mode="loop", host="gpu")))
    m["CURRENT"].write_text(json.dumps(dict(anima="alice")))
    m["repair_meeting_face"]("bob")
    m["face_ssh"].assert_not_called()
    m["repair_meeting_face"]("alice")
    assert m["start_face_tunnel"].call_count == int(not tunnel)
    assert m["face_up"].call_count == int(restart)
    if restart:
        m["repair_meeting_face"]("alice")
        m["face_up"].assert_called_once_with("alice")


@pytest.mark.parametrize(
    "frames,expected",
    [(["a", "b"], False), (["a", "a", "a", "b"], True), (["a", "a", "a", "a", "a"], True), ([""], False)],
)
def test_obs_motion_is_independent_of_face_socket(controller, monkeypatch, frames, expected):
    monkeypatch.setenv("ANIMA_MEETING_BODY", "1")
    m = controller
    m.update(
        in_vm=lambda: True,
        cdp_eval=Mock(return_value=True),
        cdp_call=Mock(),
        obs_request=Mock(side_effect=[({"outputActive": True}, {}), *(({"imageData": f}, {}) for f in frames)]),
        log=Mock(),
    )
    m["check_camera_motion"]()
    assert m["cdp_call"].call_count == int(expected)
    if expected:
        m["cdp_call"].assert_called_once_with("Page.bringToFront", {})
        assert ("still static" in m["log"].call_args.args[0]) == (frames[-1] == "a")


def test_front_guard_restores_only_the_meeting_page(controller, tmp_path):
    m = controller
    current = tmp_path / "current.json"
    current.touch()
    m.update(
        CURRENT=current,
        mac_meeting_guest=lambda: True,
        bridge_pid=Mock(side_effect=[123, 123, 123, 456]),
        cdp_eval=Mock(side_effect=[True, False, False]),
        control=Mock(side_effect=[{"_status": 0}, {"_status": 200}]),
        cdp_call=Mock(),
    )
    m["keep_bridge_front"](123)
    m["cdp_call"].assert_called_once_with("Page.bringToFront", {})
    assert not (tmp_path / "front-123.lock").exists()


def test_front_guard_respects_audio_and_guest_boundary(controller, tmp_path):
    import fcntl

    m = controller
    current = tmp_path / "current.json"
    current.touch()
    m.update(
        CURRENT=current,
        mac_meeting_guest=lambda: False,
        bridge_pid=Mock(side_effect=[123, None]),
        cdp_eval=Mock(return_value=False),
        control=Mock(return_value={"_status": 200}),
        cdp_call=Mock(),
    )
    m["keep_bridge_front"](123)
    m["bridge_pid"].assert_not_called()
    m["mac_meeting_guest"] = lambda: True
    with (tmp_path / "zoom-controls.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        m["keep_bridge_front"](123)
    m["cdp_call"].assert_not_called()
