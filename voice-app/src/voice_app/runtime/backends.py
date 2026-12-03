"""In-memory mock appointment backend with idempotency keys."""
from __future__ import annotations

SLOTS = {
    "morning": ["Tuesday at 9am", "Wednesday at 10am", "Thursday at 11am"],
    "afternoon": ["Tuesday at 2pm", "Wednesday at 3pm", "Thursday at 4pm"],
    "any": ["Tuesday at 9am", "Wednesday at 3pm", "Thursday at 11am"],
}


class Appointments:
    def __init__(self):
        self._appt = {"id": "appt-1", "date": "Friday at 2pm", "provider": "Dr. Lee", "status": "booked"}
        self.booked: list[tuple[str, str]] = []
        self.cancelled: list[tuple[str, str]] = []
        self._done: dict[str, dict] = {}

    def current(self, caller: str = "") -> dict:
        return dict(self._appt)

    def slots(self, pref: str = "any") -> list[str]:
        return list(SLOTS.get(pref, SLOTS["any"]))

    def book(self, slot: str, idem_key: str) -> dict:
        if idem_key in self._done:
            return self._done[idem_key]
        self.booked.append((slot, idem_key))
        r = self._done[idem_key] = {"id": f"appt-{len(self.booked) + 1}", "slot": slot}
        return r

    def cancel(self, appt_id: str, idem_key: str) -> dict:
        if idem_key in self._done:
            return self._done[idem_key]
        self.cancelled.append((appt_id, idem_key))
        self._appt["status"] = "cancelled"
        r = self._done[idem_key] = {"id": appt_id, "status": "cancelled"}
        return r
