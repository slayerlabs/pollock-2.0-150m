"""Backend-neutral experiment tracking contract used by the training loop."""


class Tracker:
    backend = 'none'

    def log_metrics(self, metrics, step=None):
        raise NotImplementedError

    def log_message(self, message, level='info'):
        raise NotImplementedError

    def checkpoint(self, step, tokens):
        raise NotImplementedError

    def finish(self, state='finished', timeout=5):
        raise NotImplementedError

    def state_dict(self):
        raise NotImplementedError

    def status_message(self):
        return ''
