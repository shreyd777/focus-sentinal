import winsound

try:
    from winotify import Notification, audio
    HAS_WINOTIFY = True
except ImportError:
    HAS_WINOTIFY = False


class DesktopNotifier:
    def __init__(self, app_name: str = "Focus & Posture Sentinel"):
        self.app_name = app_name

    def send_alert(self, title: str, message: str) -> None:
        print(f"[ALERT] {title} — {message}")
        if HAS_WINOTIFY:
            try:
                toast = Notification(
                    app_id=self.app_name,
                    title=title,
                    msg=message,
                    duration="short",
                )
                toast.set_audio(audio.Default, loop=False)
                toast.show()
                return
            except Exception as err:
                print(f"[Notifier Fallback] Toast failed ({err}), using chime.")

        # Fallback subtle beep if Windows toast notifications are muted/unavailable
        try:
            winsound.Beep(650, 180)
        except RuntimeError:
            pass