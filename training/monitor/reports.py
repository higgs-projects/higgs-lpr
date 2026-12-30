"""Read formal evaluation scores and live counters separately."""

from training.evaluation import SOURCES

from . import read


def evaluation(folder, meta, tested):
    if not meta["args"].get("formal"):
        return None
    directory = folder / "benchmarks/v2"
    order = ["internal", *SOURCES]
    done = {t["source"] for t in tested}
    ref = read(directory / "reference.json").get("counts", {})
    acceptance = read(folder / "acceptance.json").get("status")
    stage = next((s for s in order if s not in done), "reference" if not ref else "acceptance")
    if acceptance in ("ready", "awaiting_review", "failed") and stage == "acceptance":
        stage = "done"
    else:
        acceptance = None
    data = meta.get("data") or {}
    n = data.get("recognition", data).get("test", {}).get("plates")
    budget = n if stage in ("internal", "reference") else None
    result = dict(order=order, stage=stage, budget=budget, acceptance=acceptance)
    if ref:
        result["reference"] = dict(
            plates=ref["plates"], exact=ref.get("repeat_exact", 0) + ref.get("no_repeat_exact", 0)
        )
    live = read(folder / "evaluation-progress.json")
    if live.get("source") == stage:
        seen, exact, total = (live.get(k) for k in ("seen", "exact", "budget"))
        if all(type(k) is int for k in (seen, exact, total)) and 0 <= exact <= seen <= total and total:
            result.update(seen=seen, exact=exact, budget=total)
    return result
