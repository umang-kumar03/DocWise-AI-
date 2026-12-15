"""Normalize complete quantities without equating a percent, year and amount."""

import re
from dataclasses import dataclass
from decimal import Decimal

from docwise.preprocessing.tables import SCALE_WORDS

SCALES = "|".join(sorted((s for s in SCALE_WORDS if len(s) > 1), key=len, reverse=True))
CURRENCY = {"$": "usd", "₹": "inr", "rs": "inr", "€": "eur", "£": "gbp"}
MONEY = r"usd|inr|eur|gbp|rs\.?|[$₹€£]"
NUMBER = re.compile(
    rf"(?<![\w.])(?P<neg>[-−(])?[ \t]*(?P<cur>{MONEY})?[ \t]*"
    r"(?P<num>-?(?:\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?P<exp>[eE][+-]?\d{1,3})?"
    rf"(?!\d|[,.]\d|[eE][+-]?\d)(?:[ \t]*(?P<unit>%|percent\b|(?:{SCALES})\b))?",
    re.I,
)


@dataclass(frozen=True)
class Amount:
    value: Decimal
    currency: str
    percent: bool
    raw: str

    def supports(self, claim):
        return (
            self.value == claim.value
            and self.percent == claim.percent
            and (not claim.currency or self.currency == claim.currency)
        )


def amounts(text):
    for m in NUMBER.finditer(text):
        unit = (m["unit"] or "").lower()
        cur = (m["cur"] or "").lower().rstrip(".")
        v = Decimal(m["num"].replace(",", "") + (m["exp"] or ""))
        if m["neg"] and (m["neg"] != "(" or text[m.end() :].startswith(")")):
            v = -abs(v)
        yield Amount(v * int(SCALE_WORDS.get(unit, 1)), CURRENCY.get(cur, cur), unit in ("%", "percent"), m[0].strip())


def operand_supported(value, unit, source, label):
    currency = re.search(rf"(?<!\w)(?:{MONEY})(?!\w)", unit, re.I)
    scale = re.search(rf"\b(?:{SCALES}|percent)\b|%", unit, re.I)
    claim = next(amounts(f"{currency[0] if currency else ''}{Decimal(str(value)):f} {scale[0] if scale else ''}"))
    years = re.findall(r"\b(?:19|20)\d\d\b", label)
    if years and not all(y in source for y in years):
        return False
    # A year-keyed table cell is authoritative over other values in that row.
    if years:
        key = row_key(re.sub(r"\b(?:19|20)\d{2}\b", "", label))
        source = contextual_source(source, key, years)
        if re.search(r"\b(?:19|20)\d\d:", source):
            source = "\n".join(line.partition(":")[2] for line in source.splitlines())
        elif len(set(re.findall(r"\b(?:19|20)\d\d\b", source))) > 1:
            # Bind simple prose pairs such as "100 crore in 2022 and 240 crore in 2025".
            pairs = re.split(r"\b(?:and|versus|vs)\b|[;\n]", source, flags=re.I)
            source = "\n".join(part for part in pairs if years[0] in part)
    return any(a.supports(claim) for a in amounts(source))


def row_key(label):
    """Only collapse aliases when the *whole* label denotes the same metric."""
    raw = " ".join(re.findall(r"[a-z0-9]+", label.casefold()))
    for canonical, pattern in (
        ("revenue", r"(?:(?:total|consolidated) )?(?:net sales|revenues?)|consolidated sales"),
        ("net income", r"net (?:profit|income|earnings)"),
        ("operating income", r"operating (?:income|profit)|income from operations"),
    ):
        if re.fullmatch(pattern, raw):
            return canonical
    return raw


def semantic(text):
    if re.search(r"\b(operating (?:income|profit)|income from operations)\b", text, re.I):
        return "operating income"
    if re.search(r"\b(?:net income|net profit)\b", text, re.I):
        return "net income"
    if re.search(r"\btotal assets\b", text, re.I):
        return "total assets"
    if re.search(r"\b(?:revenues?|net sales|consolidated sales)\b", text, re.I):
        return "revenue"
    return ""


def contextual_source(source, metric, years):
    """Restrict serialized table evidence to a metric and its requested columns."""
    if not re.search(r"\|\s*(?:19|20)\d{2}:", source):
        return source
    unit = re.search(rf"(?im)^Units:[^\n]*?\b({SCALES})\b", source)
    cells = []
    for line in source.splitlines():
        label, *parts = line.split("|")
        if metric and row_key(label) != metric:
            continue
        if metric == "revenue" and re.search(
            r"\b(deferred|segment|services?|products?|unearned|regional|operating costs?)\b", label, re.I
        ):
            continue
        for part in parts:
            year, sep, value = part.strip().partition(":")
            if not sep or (years and year not in years):
                continue
            if unit and not re.search(rf"\b(?:{SCALES})\b|%", value, re.I):
                value += " " + unit[1]
            cells.append(f"{year}: {value}")
    return "\n".join(cells)
