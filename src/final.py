from blend import automatic, OUT
from core import metrics, VERT
from collections import Counter
import re, json


def restore(t, r):
    if t == "NONE":
        return t
    texts = [m["text"] for m in r["messages"] if not m["side"]]
    if any(t in text for text in texts):
        return t
    for text in texts:
        m = re.search(r"\s+".join(map(re.escape, t.split())), text, re.I)
        if m:
            return m[0]
    return None


def votes(second=False):
    mapping = json.loads(
        (OUT / ("second.json" if second else "blind.json")).read_text()
    )
    d = {}
    for v in VERT:
        path = OUT / (f"second_{v}.json" if second else f"votes_{v}.json")
        if not path.exists():
            continue
        choice = json.loads(path.read_text(encoding="utf-8-sig"))
        wrong = [k for k in choice if int(k) >= len(mapping) or mapping[int(k)][2] != v]
        if wrong:
            raise ValueError((v, wrong))
        for k, (split, i, vert) in enumerate(mapping):
            if vert == v:
                d[split, i] = str(choice.get(str(k), "NONE")).strip()
    return d


def combine(name, decisions):
    rows, opts, pred = automatic(name)
    strategies = {
        k: pred.copy() for k in ("auto", "vote", "mix", "careful", "agreement")
    }
    for i, (r, o, base) in enumerate(zip(rows, opts, pred)):
        if (name, i) not in decisions:
            continue
        raw = decisions[name, i]
        t = restore(raw, r)
        if t is None:
            print("not found", name, i, r["vertical"], raw)
            continue
        top = o[0][0] if o else 0
        score = max([s for s, p in o if p == t] or [0])
        strategies["vote"][i] = t
        if t == "NONE":
            if top < 0.72:
                strategies["mix"][i] = t
            if top < 0.56:
                strategies["careful"][i] = t
        elif score >= 0.135 or base == "NONE" or top < 0.67:
            strategies["mix"][i] = t
            if score >= 0.22:
                strategies["careful"][i] = t
        if t == "NONE" or base != "NONE":
            strategies["agreement"][i] = t
    return rows, strategies
