"""Conservative corrections for unambiguous amounts and offer cues."""

import re
from prices import clean


def revise(r, top, prob, p):
    price = top if p == "NONE" else p
    if price == "NONE" or not re.search(r"\d", price):
        return p
    found = []
    pat = re.compile(r"(?<!\d)" + re.escape(price) + r"(?!\d)")
    for m in r["messages"]:
        if m["side"]:
            continue
        txt = clean(m["text"])
        for k in pat.finditer(txt):
            a = " ".join(txt[: k.start()].lower().split())
            b = " ".join(txt[k.end() :].lower().split())
            found.append((a, b))
    if not found:
        return p
    if p != "NONE":
        if all(
            re.match(r"^(?:%|процент(?:ов|а)?\b|на доставк|скидк|доплат)", b)
            or re.search(
                r"\b(?:скидка|скидку|скинете|сбросите|скиньте|скинуть|доплата|доплатой|доплату)(?: в| на)?$",
                a,
            )
            for a, b in found
        ):
            return "NONE"
        return p
    if prob < 0.065 or re.fullmatch("0+", price):
        return p
    buyer = " ".join(clean(m["text"]).lower() for m in r["messages"] if not m["side"])
    if re.search(r"обмен|доплат|меняться|бартер", buyer):
        return p
    for a, b in found:
        if re.match(
            r"^(?:год|дн|час|мес|мин|чел|вид|штук|шт\b|км|кв|раз|рублей скид|%|\+\s*[а-я]|[а-я]{2,}\s+назад)",
            b,
        ):
            continue
        if re.search(r"не (?:готов|могу)|\b(?:вчера|раньше|был|были)\b", a[-45:]):
            continue
        if re.search(
            r"\b(?:предлагаю|могу предложить|готов[ыа]? на|заберу за|готов[ыа]? за|есть на руках|куплю за)[: ]*$",
            a,
        ) or re.match(r"^(?:и по рукам|заберу\b|отдадите\b|готов забрать)", b):
            if re.fullmatch(r"тис(?:ч|яч)?\b.*", b):
                continue
            return price
    return p
