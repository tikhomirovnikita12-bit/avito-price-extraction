import json
from final import restore
from blend import automatic, OUT
from core import VERT
from policy import select
from signals import revise


def get_votes():
    order = json.loads((OUT / "challenge.json").read_text())
    out = {}
    for v in VERT:
        f = OUT / f"judge_{v}.json"
        d = json.loads(f.read_text(encoding="utf-8-sig"))
        assert all(order[int(k)][2] == v for k in d)
        for j, (s, i, vert) in enumerate(order):
            if vert == v:
                out[s, i] = d.get(str(j), "NONE")
    return out


def evaluate(name, r, ch):
    old = ch["arbitration"]
    options = automatic(name)[1]
    d = get_votes()
    out = {
        k: old.copy()
        for k in ["old", "new", "shared", "precision", "recall", "moderate"]
    }
    for i, (row, p, auto, o) in enumerate(zip(r, old, ch["auto"], options)):
        t = restore(d.get((name, i), p), row)
        if t == p or t is None:
            continue
        out["new"][i] = t
        if t == auto:
            out["shared"][i] = t
        if p != "NONE" and t == "NONE":
            out["precision"][i] = t
        if p == "NONE" and t != "NONE":
            out["recall"][i] = t
        if (
            t == auto
            or (p == "NONE" and t != "NONE" and o[0][0] > 0.09)
            or (p != "NONE" and t == "NONE" and o[0][0] < 0.65)
        ):
            out["moderate"][i] = t
    out["refined"] = [
        select(row, p, t, restore(d[name, i], row) if (name, i) in d else None)
        for i, (row, p, t) in enumerate(zip(r, old, out["moderate"]))
    ]
    out["signals"] = [
        revise(row, o[0][1], o[0][0], price) if o else price
        for row, o, price in zip(r, options, out["refined"], strict=True)
    ]
    return out
