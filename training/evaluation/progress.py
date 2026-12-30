"""Throttled counters for the monitor, separate from final scores."""

from time import monotonic

from training.artifacts import write_json


class EvaluationProgress:
    def __init__(self, folder, source):
        self.path = folder / "evaluation-progress.json"
        self.source = source
        self.next_update = 0

    def __call__(self, seen, exact, budget):
        now = monotonic()
        if now < self.next_update and seen != budget:
            return
        self.next_update = now + 5
        print(f"Evaluating {self.source} {seen} / {budget} exact={exact}", flush=True)
        write_json(self.path, dict(source=self.source, seen=seen, exact=exact, budget=budget))
