"""One schema for Android, iOS, macOS and offline replay. Run with --check in CI."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Persistent key, group, title, default, min, max, unit, optional lower-bound key and offset.
# Store integers only. Convert units exactly once at the native engine boundary.
FIELDS = [
    ("correctZero", "读号与筛选", "省份后第二位 0 转 O", 1, 0, 1, "bool"),
    ("minDetection", "读号与筛选", "最低检测置信度", 40, 35, 90, "%"),
    ("minMean", "读号与筛选", "最低字符均值", 65, 40, 99, "%"),
    ("stableDetection", "稳定读数", "检测置信度", 53, 35, 99, "%", "minDetection"),
    ("stableMean", "稳定读数", "字符均值", 88, 55, 100, "%", "minMean"),
    ("stableWeak", "稳定读数", "最低单字置信度", 58, 20, 100, "%"),
    ("glareScan", "强光与暗光", "强光补扫（Gamma 与均衡化）", 1, 0, 1, "bool"),
    ("brightLuma", "强光与暗光", "高光亮度下限", 240, 190, 255, ""),
    ("darkLuma", "强光与暗光", "暗区亮度上限", 48, 10, 100, ""),
    ("dimBoost", "强光与暗光", "暗牌提亮", 1, 0, 1, "bool"),
    ("dimLuma", "强光与暗光", "暗牌亮度上限", 60, 10, 120, ""),
    ("glareCTC", "强光与暗光", "强光 CNN + CTC 补读", 1, 0, 1, "bool"),
    ("washedLuma", "强光与暗光", "泛白牌亮度下限", 192, 130, 255, ""),
    ("expand", "自适应扩框", "启用扩框", 1, 0, 1, "bool"),
    ("edgeLuma", "自适应扩框", "亮边亮度下限", 220, 150, 255, ""),
    ("edgeDelta", "自适应扩框", "两侧亮度差下限", 12, 1, 80, ""),
    ("margin", "自适应扩框", "强光侧或暗牌左侧扩框", 6, 1, 15, "%"),
    ("checkMargin", "自适应扩框", "强光二次核对扩框", 8, 2, 20, "%", "margin", 1),
    ("retryMargin", "自适应扩框", "高清重试左侧扩框", 4, 1, 15, "%"),
    ("singleRow", "原版 CNN + CTC 补读", "疑似双行牌按单行补读", 1, 0, 1, "bool"),
    ("doubleLimit", "原版 CNN + CTC 补读", "双行检测置信度上限", 70, 36, 100, "%", "minDetection", 1),
    ("wideRatio", "原版 CNN + CTC 补读", "高置信读数的宽高比下限", 25, 15, 50, "x10"),
    ("formatRetry", "原版 CNN + CTC 补读", "号码格式异常时补读", 1, 0, 1, "bool"),
    ("formatDetection", "原版 CNN + CTC 补读", "格式补读最低检测置信度", 70, 35, 100, "%", "minDetection"),
    ("policeRetry", "原版 CNN + CTC 补读", "警牌补读", 1, 0, 1, "bool"),
    ("redDelta", "原版 CNN + CTC 补读", "末字红色差下限", 36, 5, 120, ""),
    ("retryMean", "原版 CNN + CTC 补读", "补读字符均值", 94, 60, 100, "%", "minMean"),
    ("retryWeak", "原版 CNN + CTC 补读", "补读最低单字置信度", 75, 30, 100, "%"),
    ("overrideMean", "原版 CNN + CTC 补读", "覆盖可靠读数的字符均值", 98, 75, 100, "%", "retryMean"),
    ("overrideWeak", "原版 CNN + CTC 补读", "覆盖可靠读数的最低单字置信度", 88, 45, 100, "%", "retryWeak"),
    ("policeLive", "实时扫描", "允许警牌连续确认", 1, 0, 1, "bool"),
    ("quickMargin", "实时扫描", "警牌快扫左侧扩框", 4, 1, 15, "%"),
    ("frames", "实时扫描", "确认帧数", 3, 2, 5, "帧"),
    ("hdScan", "手机实时扫描", "中心高清补扫与复核", 1, 0, 1, "bool"),
]


# Each position names an allowed character set. Literal prefixes use singleton sets.
DIGITS = "0123456789"
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
REGION = "京津冀晋蒙辽吉黑沪苏浙皖闽赣鲁豫鄂湘粤桂琼渝川贵云藏陕甘青宁新"
SYMBOL = DIGITS + LETTERS
PREFIX = (REGION, LETTERS + "O")
ENERGY = "ABCDEFGHJK"
COMMON = (PREFIX + (SYMBOL,) * 5, PREFIX + (ENERGY, SYMBOL) + (DIGITS,) * 4,
          PREFIX + (DIGITS,) * 5 + (ENERGY,))
SUFFIX = (PREFIX + (SYMBOL,) * 4 + ("学警港澳挂领使",),)
SPECIAL = (("民", "航") + (SYMBOL,) * 5, ("使领",) + (DIGITS,) * 6,
           *(("W", "J") + (SYMBOL + "IO",) * count for count in (6, 7)))
DOUBLE = ((REGION,) + (DIGITS,) * 7,)
DEFAULTS = {row[0]: row[3] for row in FIELDS}


def matches(number, formats):
    return any(len(number) == len(pattern) and all(c in allowed for c, allowed in zip(number, pattern))
               for pattern in formats)


def display_number(raw, reference=False):
    if DEFAULTS["correctZero"] and raw[1:2] == "0":
        candidate = raw[:1] + "O" + raw[2:]
        if reference or matches(candidate, COMMON + SUFFIX):
            return candidate
    return raw


def plausible(number, double, detection, mean):
    formats = COMMON + SUFFIX + SPECIAL + (DOUBLE if double else ())
    return (detection >= DEFAULTS["minDetection"] / 100 and mean >= DEFAULTS["minMean"] / 100
            and matches(number, formats))


def cpp_formats():
    declarations = []
    for name, patterns in (("Common", COMMON), ("Suffix", SUFFIX), ("Special", SPECIAL), ("Double", DOUBLE)):
        checks = []
        for i, pattern in enumerate(patterns):
            values = ", ".join(f'U"{chars}"' for chars in pattern)
            declarations.append(f"inline constexpr std::u32string_view format{name}{i}[] = {{{values}}};")
            checks.append(f"matchesFormat(s, format{name}{i})")
        declarations.append(f"inline bool matches{name}(std::u32string_view s) {{ return " + " || ".join(checks) + "; }")
    return "\n".join(declarations)


def generate(java):
    fields, props, assignments = [], [], []
    defaults = {row[0]: row[3] for row in FIELDS}
    assert len(defaults) == len(FIELDS)
    for i, (key, group, title, initial, low, high, unit, *floor) in enumerate(FIELDS):
        minimum = floor[0] if floor else ""
        gap = floor[1] if len(floor) == 2 else 0
        assert low <= initial <= high and (not minimum or initial >= defaults[minimum] + gap)
        row = f'"{key}", "{group}", "{title}", {initial}, {low}, {high}, "{unit}", "{minimum}", {gap}'
        fields.append(f"        new Field({row})" if java else "    {" + row + "}")
        kind = (
            ("boolean" if java else "bool") if unit == "bool" else "float" if unit in ("%", "x10") else "int"
        )
        scale = {"bool": " != 0", "%": " / 100.f", "x10": " / 10.f"}.get(unit, "")
        if java:
            props.append(f"    public final {kind} {key};")
            assignments.append(f"        {key} = FIELDS.get({i}).read(values){scale};")
        else:
            props.append(f"    {kind} {key} = {initial}{scale};")
            assignments.append(f'        if (key == "{key}") {{ {key} = value{scale}; return; }}')
    rows = ",\n".join(fields)
    declarations, init = "\n".join(props), "\n".join(assignments)
    header = "// Generated by apps/shared/inference/generate_rules.py. Edit the schema there.\n"
    if java:
        return (
            header
            + f"""package dev.higgs.lpr.engine;

import java.util.*;

public final class Rules {{
    public record Field(String key, String group, String title, int initial, int low, int high,
                        String unit, String floor, int gap) {{
        public int read(Map<String, ?> values) {{
            Object v = values.get(key);
            return v instanceof Integer n && n >= low && n <= high ? n : initial;
        }}
    }}
    public static final List<Field> FIELDS = Collections.unmodifiableList(Arrays.asList(
{rows}
    ));
    public static final Rules DEFAULT = new Rules(Collections.emptyMap());
{declarations}

    private final int[] nativeValues;
    int[] nativeValues() {{ return nativeValues.clone(); }}

    public Rules(Map<String, ?> values) {{
        nativeValues = new int[FIELDS.size()];
        for (int i=0;i<nativeValues.length;i++) nativeValues[i]=FIELDS.get(i).read(values);
{init}
    }}
}}
"""
        )
    return (
        header
        + f"""#pragma once
#include <string_view>

namespace plate {{
template<std::size_t N>
inline bool matchesFormat(std::u32string_view s, const std::u32string_view (&pattern)[N]) {{
    if (s.size()!=N) return false;
    for (std::size_t i=0; i<N; ++i)
        if (pattern[i].find(s[i])==std::u32string_view::npos) return false;
    return true;
}}
{cpp_formats()}
struct RuleField {{
    const char *key, *group, *title;
    int initial, low, high;
    const char *unit, *floor;
    int gap;
}};
inline constexpr RuleField ruleFields[] = {{
{rows}
}};
struct Rules {{
{declarations}
    void set(std::string_view key, int value) {{
        for (auto &field : ruleFields) {{
            if (key != field.key) continue;
            if (value < field.low || value > field.high) return;
            assign(key, value);
            return;
        }}
    }}
private:
    void assign(std::string_view key, int value) {{
{init}
    }}
}};
}}
"""
    )


if __name__ == "__main__":
    for java, target in [
        (True, "apps/android/app/src/main/java/dev/higgs/lpr/engine/Rules.java"),
        (False, "apps/shared/inference/Rules.hpp"),
    ]:
        path, code = ROOT / target, generate(java)
        if "--check" in sys.argv:
            if path.read_text() != code:
                raise SystemExit(f"Regenerate {target} with python3 apps/shared/inference/generate_rules.py")
        else:
            path.write_text(code)
