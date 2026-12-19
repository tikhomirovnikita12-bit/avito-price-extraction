"""Context checks independent of record identifiers and validation labels."""

import re
from prices import clean


def irrelevant(left, right):
    l = " ".join(left.lower().split())
    r = " ".join(right.lower().split())
    # Past transactions and financing alone are not new offers.
    if re.search(
        r"\b(?:продал[аи]?|продан[аоы]?|покупал[аи]?|купил[аи]?|брала?|уш[её]л|ушла) +за$",
        l,
    ):
        return True
    if re.search(
        r"\b(?:одобрил[аи]?|получить кредит|ипотека одобрена)(?: на| в размере| сумму| мне| около|[ +\-≈])*$",
        l,
    ):
        return True
    if re.search(
        r"\b(?:по низу рынка|рыночная стоимость|средняя по рынку|оценка авито)$", l
    ):
        return True
    if re.search(
        r"\b(?:так же|по прежнему|как раньше|вс[её] так же)[ \-–—]*$", l
    ) and re.match(r"^[ ,\-]*(?:верно|правильно|да)\b", r):
        return True
    return False


def postprocess(row, price, judge):
    if price == "NONE":
        return price
    contexts = []
    for m in row["messages"]:
        if m["side"]:
            continue
        txt = m["text"]
        for k in re.finditer(r"(?<!\d)" + re.escape(price) + r"(?!\d)", txt):
            contexts.append((clean(txt[: k.start()]), clean(txt[k.end() :])))
    if contexts and all(irrelevant(l, r) for l, r in contexts):
        return "NONE"
    if row["vertical"] == "Realty" and contexts:
        if all(
            re.search(r"\b(?:мне|нам|ему|ей)\s*$", l, re.I)
            and re.match(r"\s*(?:лет|год|,)", r, re.I)
            for l, r in contexts
        ):
            return "NONE"
        if all(
            re.search(r"рассроч\w*[^.!]{0,40}\bпо\s*$", l, re.I)
            and re.match(r"\s*в месяц", r, re.I)
            for l, r in contexts
        ):
            return "NONE"
        for l, r in contexts:
            suffix = re.match(r"(?:/мес(?:яц)?|\+\s*ку)\b", r, re.I)
            if suffix and any(
                not m["side"] and price + suffix[0] in m["text"]
                for m in row["messages"]
            ):
                return price + suffix[0]
        buyer = " ".join(m["text"] for m in row["messages"] if not m["side"])
        if re.search(r"в какой валюте|какая валюта", buyer, re.I) and re.search(
            r"написано\s*" + re.escape(price), buyer, re.I
        ):
            return "NONE"
    if row["vertical"] == "Services" and judge == "NONE" and contexts:
        if all(
            re.search(r"\b(?:отдам за|продам за|продаю за)\s*$", l, re.I)
            or re.search(r"\b(?:шт|гб|gb|ssd|арт)\b", l, re.I)
            for l, r in contexts
        ):
            return "NONE"
    if price.endswith(".") and not re.search(r"т\.\s?р\.$", price, re.I):
        price = price[:-1]
    return price


def select(row, old, moderate, judge):
    if row["vertical"] == "Services":
        p = judge if old == "NONE" and judge else old
    elif judge and judge != "NONE" and re.search(r"\d['’]\d", judge):
        p = judge
    elif judge and re.search(r"\d+\s*(тыс[а-я]*|руб[а-я]*)\s+за\s+\d+", old, re.I):
        p = judge
    elif re.search(r"т\.\s?р\.$", old, re.I) and judge == old[:-1]:
        p = old
    elif old != "NONE" and moderate == "NONE":
        p = old
    elif (
        old != "NONE"
        and moderate != "NONE"
        and re.findall(r"\d+", old) == re.findall(r"\d+", moderate)
    ):
        p = old
    else:
        p = moderate
    return postprocess(row, p, judge)
