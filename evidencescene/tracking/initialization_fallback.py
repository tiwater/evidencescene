"""Choose the pose backend for a stream on its first registered observation."""


class InitializationFallbackBackend:
    """Own one primary backend and lazily construct an alternate on first-view abstention.

    Both backends receive the same first observation. An alternate that issues a
    pose owns the subsequent stream in its own gauge. If both abstain, the primary
    continues with its first observation already consumed. Closing this wrapper
    closes the backend it owns.
    """

    def __init__(self, primary, alternate_factory):
        self._active = primary
        self._alternate_factory = alternate_factory
        self._choice = None

    def track_registered(self, frame):
        if self._active is None:
            raise RuntimeError("pose backend is closed")
        try:
            row = self._active.track_registered(frame)
            if self._choice is None:
                primary_issued = row["camera_from_object"] is not None
                alternate_issued = None
                if not primary_issued:
                    alternate = self._alternate_factory()
                    try:
                        alternative = alternate.track_registered(frame)
                        alternate_issued = alternative["camera_from_object"] is not None
                    except BaseException:
                        alternate.close()
                        raise
                    if alternate_issued:
                        old, self._active = self._active, alternate
                        old.close()
                        row = alternative
                    else:
                        alternate.close()
                self._choice = dict(
                    source_hash=frame.evidence_hash,
                    selected="alternate" if alternate_issued else "primary",
                    primary_issued=primary_issued,
                    alternate_issued=alternate_issued,
                )
                self._alternate_factory = None
            return {**row, "initialization_choice": self._choice.copy()}
        except BaseException:
            self.close()
            raise

    def close(self):
        active, self._active = self._active, None
        self._alternate_factory = None
        if active is not None:
            active.close()
