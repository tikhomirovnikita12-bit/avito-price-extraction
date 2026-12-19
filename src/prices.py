import re

# Preserve character offsets in the original message, including NBSP.
MASK = re.compile(r"<[^<>\n]{1,70}>|\\u[0-9a-fA-F]{4}")
SPACE = r"[ \u00a0\u202f\t]*"
NUM = r"\d+(?:[.,]\d+)*(?:[ \u00a0\u202f]+\d{3}(?!\d))*"
UNIT = r"(?:тысяч(?:и|у|а)?|тыщ[аиу]?|тыс|миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|кк|[кkтtм])"
RUB = r"(?:руб(?:лей|ля|ль)?|р|rub|доллар(?:а|ов)?|евро|[₽$€])"
SUFFIX = rf"(?:[тt]\s?\.{SPACE}[рp]\.?|[тt]{SPACE}[рp]|{UNIT}(?:\.?{SPACE}{RUB})?|{RUB})(?![a-zа-яё])"
WORDS = (
    r"полтора|полторы|полмиллиона|половину|пол цены|пят[её]рку|сотку|сотня|полтинник|десятку|"
    r"один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|"
    r"двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|"
    r"четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тысяч[аиу]?|тыщ[аиу]?|миллион(?:а|ов)?|лям(?:а|ов)?|лимон|мильон|милион"
)
WORDS += "|единичку|тр[её]хсот|лямон|двестиписят"
PRICE = re.compile(
    rf"(?P<n>{NUM}|(?<!\w)(?:{WORDS})(?: +(?:{WORDS}))*(?!\w))(?P<u>{SPACE}{SUFFIX})?",
    re.I,
)
TAIL = re.compile(rf"{SPACE}\d{{1,3}}(?!\d)(?:{SPACE}{SUFFIX})?", re.I)


def clean(text):
    return MASK.sub(lambda m: " " * len(m[0]), text)


def spans(text):
    s = clean(text)
    end = 0
    for m in PRICE.finditer(s):
        if m.start() < end:
            continue
        a, b = m.span()
        if re.search(r"(?:млн|миллион[аов]*|лям|м)$", m[0], re.I):
            part = TAIL.match(s, b)
            if part and s[a : part.end()] == text[a : part.end()]:
                b = end = part.end()
        if s[a:b] != text[a:b]:
            b = m.end("n")
            if s[a:b] != text[a:b]:
                continue
        yield a, b, m.end("n")


def magnitude(n, u):
    n = n.lower()
    u = u.lower().strip()
    if not n[0].isdigit():
        return 1e6 if "миллион" in n or "лям" in n else 0
    k = "".join(n.split()).replace(",", ".")
    if k.count(".") > 1 or (
        "." in k and len(k.split(".")[1]) == 3 and k.endswith("00")
    ):
        k = k.replace(".", "")
    val = float(k[:15])
    if u.startswith(("м", "лям", "кк")):
        val *= 1e6
    elif u.startswith(("т", "к", "k", "t")):
        val *= 1000
    return val
