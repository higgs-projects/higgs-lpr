"""Image-only rules. No labels, model outputs or source-specific percentiles enter the score."""

LEVELS = ("L0", "L1", "L2", "L3", "L4")
TIMES = ("day", "night", "uncertain", "na")
TAGS = ("directional", "diffuse", "small", "glare", "noisy_dark", "blocks", "low_contrast", "other")
CUTS = (0.95, 1.45, 2.10, 2.85)


def period(r):
    if r["source"] == "cblprd":
        return "na"
    if r["time_of_day"] in ("day", "night"):
        return r["time_of_day"]
    if r["mean"] < 0:
        return "uncertain"
    if r["mean"] >= 94 and r["top"] >= 79 and r["p90"] >= 128 and r["dark"] <= 0.34:
        return "day"
    if (
        r["mean"] <= 47
        and r["top"] <= 58
        and r["top_bright"] <= 0.06
        and (r["dark"] >= 0.52 or r["p90"] <= 76)
    ):
        return "night"
    return "uncertain"


def grade(r):
    light = period(r)
    if not int(r["valid"]):
        return light, "invalid", (), None
    gx, gy, c = r["gx"], r["gy"], r["contrast"]
    relative = (0.6 * gx + 0.4 * gy) / (c + 4)
    detail = (0.55 * gx + 0.45 * gy) ** 0.57 * relative**0.43
    level = LEVELS[sum(detail < cut for cut in CUTS)]
    x, y = gx / (r["bx"] + 0.2), gy / (r["by"] + 0.2)
    hx, hy = r["hx"] / max(gx, 0.001), r["hy"] / max(gy, 0.001)
    tags = []
    # Directional attenuation and broad softening are symptoms, not shutter/focus measurements.
    if (
        detail < 2.7
        and min(hx, hy) < 0.61
        and max(hx, hy) > 1.32 * min(hx, hy)
        and (min(gx, gy) < 0.81 * max(gx, gy) or abs(x - y) > 0.28)
    ):
        tags.append("directional")
    if detail < 2.7 and (hx + hy) < 1.26 and abs(hx - hy) < 0.13 and relative < 0.26:
        tags.append("diffuse")
    if r["width"] < 92 or r["height"] < 25:
        tags.append("small")
    if r["white"] > 0.10 and r["high"] > 246:
        tags.append("glare")
    if r["intensity"] < 85 and r["residual"] > 3.5 and r["lap"] > 1.15 * c:
        tags.append("noisy_dark")
    if r["gridx"] + r["gridy"] > 5.9:
        tags.append("blocks")
    if c < 14:
        tags.append("low_contrast")
    return light, level, tuple(tags or ["other"]), round(detail, 5)
