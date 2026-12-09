"""Choose the pose backend for a stream on its first registered observation."""


class InitializationFallbackBackend:
    """Own one primary backend and lazily construct an alternate on first-view abstention.

    Both backends receive the same first observation. An alternate that issues a
    pose owns the subsequent stream in its own gauge. If both abstain, the primary
    continues with its first observation already consumed. Closing this wrapper
    closes the backend it owns. The optional measured handoff requires registered
    multiview backends with retained snapshots. It keeps the primary running until
    five measured observations verify a transform into the published gauge.
    """

    def __init__(self, primary, alternate_factory, *, measured_handoff=False):
        self._active = primary
        self._alternate_factory = alternate_factory
        self._choice = None
        self._measured_handoff = measured_handoff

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
                        if self._measured_handoff:
                            from ._initialization_handoff import MeasuredHandoff

                            try:
                                self._active = MeasuredHandoff(
                                    self._active, alternate, row, alternative
                                )
                            except BaseException:
                                alternate.close()
                                raise
                        else:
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
