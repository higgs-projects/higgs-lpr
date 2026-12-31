"""OCR validation on the untouched validation split. Missing provinces carry no score."""

from collections import Counter, defaultdict

from training import PROVINCES


class ProvinceMetrics:
    def __init__(self):
        self.plates = Counter()
        self.prefix = Counter()
        self.exact = Counter()

    def update(self, expected, predicted, matches):
        for text, guess, correct in zip(expected, predicted, matches, strict=True):
            p = text[0]
            if p in PROVINCES:
                self.plates[p] += 1
                self.prefix[p] += int(guess[:1] == p)
                self.exact[p] += int(correct)

    def merge(self, other):
        self.plates.update(other.plates)
        self.prefix.update(other.prefix)
        self.exact.update(other.exact)

    def report(self, row=None):
        def ratio(correct, count):
            return correct / count if count else None

        n = sum(self.plates.values())
        result = dict(
            province_accuracy=ratio(sum(self.prefix.values()), n),
            prefix_macro_accuracy=ratio(
                sum(self.prefix[p] / k for p, k in self.plates.items()), len(self.plates)
            ),
            province_macro_accuracy=ratio(
                sum(self.exact[p] / k for p, k in self.plates.items()), len(self.plates)
            ),
            non_wan_accuracy=ratio(sum(self.exact.values()) - self.exact["皖"], n - self.plates["皖"]),
            provinces={
                p: dict(
                    plates=k,
                    prefix_correct=self.prefix[p],
                    exact=self.exact[p],
                    prefix_accuracy=self.prefix[p] / k,
                    plate_accuracy=self.exact[p] / k,
                )
                for p, k in sorted(self.plates.items())
            },
        )
        if row is not None:
            result["plate_accuracy"] = ratio(row["exact"], row["plates"])
            if "color_labels" in row:
                result["color_accuracy"] = ratio(row["correct_color"], row["color_labels"])
        return result


COLUMNS = [*PROVINCES, "其他", "空读", "无有效裁图"]


class PrefixMetrics(ProvinceMetrics):
    def __init__(self):
        super().__init__()
        self.confusion = defaultdict(Counter)

    def update(self, expected, predicted, matches):
        for text, guess, correct in zip(expected, predicted, matches, strict=True):
            self.predict(text, guess)
            super().update([text], [guess], [correct])

    def merge(self, other):
        super().merge(other)
        for key, counts in other.confusion.items():
            self.confusion[key].update(counts)

    def predict(self, expected, predicted):
        p = expected[0]
        if p in PROVINCES:
            guess = predicted[:1]
            column = guess if guess and guess in PROVINCES else ("其他" if guess else "空读")
            self.confusion[p][column] += 1

    def report(self):
        result = super().report()
        matrix = {}
        for p in PROVINCES:
            row = self.confusion[p]
            missing = self.plates[p] - sum(row.values())
            if missing < 0 or row[p] != self.prefix[p]:
                raise ValueError(f"Inconsistent first character counts for {p}")
            matrix[p] = [row[c] for c in COLUMNS[:-1]] + [missing]
        result.update(province_plates=sum(self.plates.values()), confusion=dict(columns=COLUMNS, rows=matrix))
        return result
