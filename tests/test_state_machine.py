import time
from src.state_machine import FocusStateMachine


def test_focused_state_passes_through_cleanly():
    fsm = FocusStateMachine(grace_period_sec=5.0, alert_cooldown_sec=30.0)
    state = fsm.update("FOCUSED", "Aligned")
    assert state.status == "FOCUSED"
    assert state.drift_progress == 0.0
    assert state.should_notify is False


def test_brief_slouch_enters_drifting_without_alerting():
    fsm = FocusStateMachine(grace_period_sec=5.0, alert_cooldown_sec=30.0)
    state = fsm.update("SLOUCHING", "Forward lean")
    assert state.status == "DRIFTING"
    assert 0.0 <= state.drift_progress < 1.0
    assert state.should_notify is False


def test_recovering_before_grace_period_resets_timer():
    fsm = FocusStateMachine(grace_period_sec=0.25, alert_cooldown_sec=30.0)
    fsm.update("SLOUCHING", "Forward lean")
    time.sleep(0.12)

    # Sit upright before grace period expires
    recovered = fsm.update("FOCUSED", "Aligned")
    assert recovered.status == "FOCUSED"

    # Slouching again should start a fresh grace timer rather than firing immediately
    re_slouch = fsm.update("SLOUCHING", "Forward lean")
    assert re_slouch.status == "DRIFTING"
    assert re_slouch.should_notify is False


def test_sustained_slouch_escalates_and_respects_cooldown():
    fsm = FocusStateMachine(grace_period_sec=0.15, alert_cooldown_sec=30.0)
    fsm.update("SLOUCHING", "Forward lean")
    time.sleep(0.18)

    first_alert = fsm.update("SLOUCHING", "Forward lean")
    assert first_alert.status == "ALERT"
    assert first_alert.drift_progress == 1.0
    assert first_alert.should_notify is True

    # Immediate next frame stays in ALERT but suppresses duplicate toast notifications
    second_frame = fsm.update("SLOUCHING", "Forward lean")
    assert second_frame.status == "ALERT"
    assert second_frame.should_notify is False