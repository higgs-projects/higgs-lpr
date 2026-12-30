"""Additional OCR breakdowns. Every target is still scored in the official total."""

from collections import Counter


class QualityMetrics:
    def __init__(self, quality):
        self.info = quality[1] if quality else None
        self.plates = Counter()
        self.exact = Counter()

    def add(self, tags, hits):
        for index, (grade, blank) in enumerate(tags):
            for key in (grade, "excluded" if blank else "filtered"):
                self.plates[key] += 1
                self.exact[key] += int(index in hits)

    def report(self, total):
        if self.info is None:
            return {}
        n = total["plates"]
        groups = {}
        for counts, expected in ((self.plates, n), (self.exact, total["exact"])):
            if (
                sum(counts[g] for g in "ABCD") != expected
                or counts["filtered"] + counts["excluded"] != expected
            ):
                raise ValueError("Quality breakdown disagrees with official scores")
        for key in ("A", "B", "C", "D", "A+B", "filtered", "excluded"):
            parts = key.split("+")
            plates = sum(self.plates[k] for k in parts)
            exact = sum(self.exact[k] for k in parts)
            groups[key] = dict(
                plates=plates,
                exact=exact,
                accuracy=exact / plates if plates else None,
                coverage=plates / n if n else None,
            )
        return {"quality": dict(**self.info, groups=groups)}
