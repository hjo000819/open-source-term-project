class SustainedCondition:
    """Track continuous measurements, resetting on false or missing input."""

    def __init__(self, duration):
        self.duration = duration
        self.started = None

    def update(self, active, now):
        if not active:
            self.started = None
            return False
        if self.started is None:
            self.started = now
        return now - self.started >= self.duration
