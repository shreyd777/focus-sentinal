from dataclasses import dataclass
import time
from typing import Optional


@dataclass
class SentinelState:
    status: str
    detail: str
    drift_progress: float = 0.0   # 0.0 to 1.0 progress through the grace period
    should_notify: bool = False
    alert_title: str = ""
    alert_message: str = ""


class FocusStateMachine:
    def __init__(self, grace_period_sec: float = 8.0, alert_cooldown_sec: float = 30.0):
        self.grace_period = grace_period_sec
        self.alert_cooldown = alert_cooldown_sec
        self._drift_start: Optional[float] = None
        self._last_alert_time: float = 0.0

    def reset_drift(self) -> None:
        self._drift_start = None

    def update(self, raw_status: str, raw_detail: str) -> SentinelState:
        # Pass setup or healthy states straight through and reset any active drift timer
        if raw_status in ("CALIBRATING", "UNCALIBRATED", "FOCUSED"):
            self._drift_start = None
            return SentinelState(status=raw_status, detail=raw_detail)

        # User is currently SLOUCHING or ASYMMETRIC -> start or advance grace timer
        now = time.monotonic()
        if self._drift_start is None:
            self._drift_start = now

        elapsed = now - self._drift_start
        progress = min(1.0, elapsed / max(0.1, self.grace_period))

        if elapsed < self.grace_period:
            return SentinelState(
                status="DRIFTING",
                detail=f"{raw_detail} ({elapsed:.1f}s / {self.grace_period:.0f}s)",
                drift_progress=progress,
            )

        # Grace period expired -> escalate to ALERT and fire toast if cooldown allows
        should_notify = (now - self._last_alert_time) >= self.alert_cooldown
        if should_notify:
            self._last_alert_time = now
            title = "Posture Check" if raw_status == "SLOUCHING" else "Shoulder Alignment Check"
            message = f"{raw_detail} for {int(elapsed)}s. Sit upright to reset."
            return SentinelState(
                status="ALERT",
                detail=f"{raw_detail} — fix posture!",
                drift_progress=1.0,
                should_notify=True,
                alert_title=title,
                alert_message=message,
            )

        return SentinelState(
            status="ALERT",
            detail=f"{raw_detail} — fix posture!",
            drift_progress=1.0,
        )