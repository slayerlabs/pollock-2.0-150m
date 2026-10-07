"""No-op tracker used when no integration is selected."""

from .base import Tracker


class NoOpTracker(Tracker):
    def __init__(self, saved_state=None):
        self.saved_state = saved_state

    def log_metrics(self, metrics, step=None):
        pass

    def log_message(self, message, level='info'):
        pass

    def checkpoint(self, step, tokens):
        pass

    def finish(self, state='finished', timeout=5):
        pass

    def state_dict(self):
        # Disabling tracking for one resumed process must not erase its run identity.
        return self.saved_state
