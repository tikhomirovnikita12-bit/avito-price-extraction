import re
import math
import numpy as np
from core import VERT
from prices import clean, spans, magnitude


def norm(s):
    return " ".join(clean(s).lower().replace("ё", "е").split())


def abstract(s):
    return re.sub(r"\d+(?:[.,]\d+)*", "9", s)


def patterns(seq):
    return [re.compile(s) for s in seq.split(";")]


BEFORE = patterns(
    r"\bза\s*$;до\s*$;по\s*$;на\s*$;в\s*$;от\s*$;бюдж|рассчит|рассчит|располага;предло|предла|даю|дам\b;готов|могу|можем;рассмотр|устро;макс|потолок|предел|край;заб|возьм|брать|покуп|куп|сним|сня;уступ|торг|отда|прода;налич|руках|деньг|имею|есть;стоит|стоим|сколько|цен;обмен|доплат|меняю;скид|скин|сбро;достав|пересыл;пример|около|район;оплат|плат|запла;только|всего|больше;[0-9]\s*[-–—]\s*$;с\s*$;[а-я]$;год|лет|мес|час|дн|дней;нуж|ищу|интерес;авито|нашел|друг|брал;договор|договорим;подъед|прие|сегод|завтра;[\d];есть\s*$"
)
AFTER = patterns(
    r"отда|отдо|отд[ао]|отдат|отпуст;прод|сдад|сдат;заб|возьм|беру|берем|куп|заби|сним;готов|могу|можем;договор|соглас|устро|вариант|пойдет;нал|кэш|руках|деньг;предло|предла|даю|дам\b;уступ|торг|скин;дорог|дешев;сегодня|завтра|прие|подъе;рассмот|можно|реал|возмож;есть|имею;макс|больше|край|послед;обмен|доплат;стоим|стоит|цена|будет сто;достав|пересыл;км|метр|кв|этаж|соток;год|лет|мес|час|мин|дней|дн|утра|вечер;штук|шт|человек|чел|комн;^\s*[-–—:хx*/]\s*\d;^\s*\?;^[-а-я%];\d;не\s|нет;если|бы\b;м2|см|мм|кг|литр|объем|размер|проц|гб;^.{0,7}(отда|заб|прод|куп|возьм);поед|вые|оформ;дади|отправ|сдела|отдад"
)
SELL = patterns(
    r"(^|\W)(нет|неа|не|никак|мало|низко|отказ|увы|дороже|маловато)(\W|$);торг|скид|уступ;цен|стои|дорог|дешев|край|миним|послед;готов|давай|соглас|забир|приезж;предло|предла|даете|дадите|бюджет;(^|\W)да(\W|$);цифр|сумм|денег;смеш|удач|шут|сами|ищи|рубл;достав|обмен|доплат;продан|брон|забро;сколько|почем;^\D{0,3}\d;вопрос|уточн|напиш|позвон;[?]"
)


def flags(pats, s):
    return [int(bool(p.search(s))) for p in pats]


def extract(row):
    msgs = row["messages"]
    texts = [norm(m["text"]) for m in msgs]
    items = []
    for i, m in enumerate(msgs):
        if m["side"]:
            continue
        txt = m["text"]
        for a, b, n in spans(txt):
            num, unit = txt[a:n], txt[n:b]
            items.append((i, a, b, num, unit, magnitude(num, unit)))
    if not items:
        return
    vals = [c[-1] for c in items]
    tags = [int(row["vertical"] == v) for v in VERT]
    for j, (i, a, b, num, unit, val) in enumerate(items):
        txt = msgs[i]["text"]
        price = txt[a:b]
        l, r = norm(txt[:a]), norm(txt[b:])
        u = unit.strip().lower()
        bare = re.sub(
            r"здравствуй\w*|добры[йе] (день|вечер)|доброе утро|привет\w*|доброго (дня|времени суток)|добрый|[^\w]+",
            "",
            l,
        )
        prev = next((texts[k] for k in range(i - 1, -1, -1) if msgs[k]["side"]), "")
        nxt = next((texts[k] for k in range(i + 1, len(msgs)) if msgs[k]["side"]), "")
        ctx = " ".join(texts[max(0, i - 2) : i])
        near = abstract(l[-48:])
        far = abstract(r[:48])
        left = abstract(l[-100:])
        right = abstract(r[:100])
        nums = [int(x[:12]) for x in re.findall(r"\d+", nxt[:120])]
        prevnums = [int(x[:12]) for x in re.findall(r"\d+", prev[-120:])]
        v = int(val)
        value_feats = [
            math.log1p(val),
            len(num),
            len(re.sub(r"\D", "", num)),
            int(num[0].isdigit()),
            v % 10 == 0,
            v % 100 == 0,
            v % 1000 == 0,
            v % 5 == 0,
            1900 <= v <= 2035,
            0 < v <= 24,
            0 < v <= 60,
            num.endswith("00"),
            num.endswith("0"),
            "." in num,
            "," in num,
            " " in num,
            "\xa0" in price,
            len(unit),
            bool(u),
            u.startswith(("к", "k", "т", "t")),
            u.startswith(("м", "л")),
            bool(re.search("руб|р|₽", u)),
            u == "м",
            len(price),
            price.isupper(),
            len(items),
            j,
            j == 0,
            j == len(items) - 1,
            val == max(vals),
            val == min(vals),
            sum(x > val for x in vals),
            vals.count(val),
            sum(c[0] == i for c in items),
            sum(c[0] == i for c in items[:j]),
            len(msgs),
            i,
            len(msgs) - 1 - i,
            i / len(msgs),
            not i,
            not nxt,
            not prev,
            len(l),
            len(r),
            len(bare),
            not bare,
            not l,
            not r,
            not re.search(r"\w", r),
            len(l.split()),
            len(r.split()),
            len(txt),
            len(prev),
            len(nxt),
            len(nxt.split()),
            "?" in txt,
            "!" in txt,
            price in prev,
            price in nxt,
            len(nums),
            len(prevnums),
            any(x > v for x in nums),
            any(x > v for x in prevnums),
            v in nums,
            v in prevnums,
            int(any(v < x <= v * 2 for x in nums)),
            int(any(v < x <= v * 2 for x in prevnums)),
            max((min(v, x) / max(1, v, x) for x in nums), default=0),
            max((min(v, x) / max(1, v, x) for x in prevnums), default=0),
        ]
        f = (
            tags
            + value_feats
            + flags(BEFORE, near)
            + flags(AFTER, far)
            + flags(SELL, nxt[:180])
            + flags(SELL, prev[-140:])
        )
        f += (
            flags(BEFORE, abstract(ctx[-70:]))[:18]
            + flags(BEFORE, left[-14:])[:18]
            + flags(AFTER, right[:18])[:17]
        )
        # Character n-grams around the selected span and the two seller turns.
        local = left[-62:] + " @ " + u + " # " + right[:62]
        context = abstract(prev[-55:]) + " | " + abstract(nxt[:85])
        baseline = (
            bool(re.search("за *$|предложить *$|бюджет.{0,10}$|максимум *$", l))
            or bool(re.search("отдад|забер|возьм|договор|продад", far[:25]))
            or (not bare and not re.search(r"\w", r) and (v >= 50 or bool(u)))
        )
        yield price, f, local, context, val if baseline else -1


def build(rows):
    prices = []
    groups = []
    values = []
    local = []
    context = []
    targets = []
    rule = []
    for i, row in enumerate(rows):
        best = (-1, "NONE")
        for p, f, l, c, b in extract(row):
            groups.append(i)
            prices.append(p)
            values.append(np.asarray(f, dtype="float32"))
            local.append(l)
            context.append(c)
            targets.append(p == row.get("target"))
            if b > best[0]:
                best = (b, p)
        rule.append(best[1])
    return dict(
        g=np.array(groups),
        price=np.array(prices, dtype=object),
        x=np.stack(values),
        local=np.array(local, dtype=object),
        context=np.array(context, dtype=object),
        y=np.array(targets, dtype="int8"),
        rule=rule,
    )
