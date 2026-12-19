from core import read, metrics, VERT, ROOT, submit
from prices import clean, spans
from collections import defaultdict
import json, random
import numpy as np

OUT = ROOT / "experiments"


def blended(name):
    rows = read(name)
    candidates = [
        (i, m["text"][a:b])
        for i, r in enumerate(rows)
        for m in r["messages"]
        if not m["side"]
        for a, b, n in spans(m["text"])
    ]
    proba = np.load(OUT / f"{name}.npy")
    a = np.mean(
        [
            np.load(OUT / "kaggle/results" / f"tiny_{i}.npy")[1:].mean(0)
            for i in [42, 137]
        ],
        axis=0,
    )
    cpu = proba @ [0.2, 0.2, 0.6]
    gpu = a[: len(cpu)] if name == "val" else a[-len(cpu) :]
    assert len(a) == len(np.load(OUT / "val.npy")) + len(np.load(OUT / "test.npy"))
    assert np.isfinite(gpu).all()
    g = defaultdict(dict)
    for (i, t), pr in zip(candidates, (cpu + gpu) / 2, strict=True):
        g[i][t] = max(pr, g[i].get(t, 0))
    return [
        sorted([(p, t) for t, p in g[i].items()], reverse=True)
        for i in range(len(rows))
    ]


def automatic(name):
    rows = read(name)
    opts = blended(name)
    pred = [o[0][1] if o and o[0][0] >= 0.4 else "NONE" for o in opts]
    return rows, opts, pred
