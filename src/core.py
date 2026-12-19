import csv
import json
from pathlib import Path
from collections import Counter

VERT = ("Goods", "Transport", "Realty", "Services")
ROOT = Path(__file__).resolve().parents[1]


def read(split):
    with (ROOT / "data" / (split + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["messages"] = json.loads(r.pop("payload"))
        assert r["vertical"] in VERT and r["chat_id"]
    return rows


def metrics(rows, predictions):
    assert len(rows) == len(predictions)
    stats = {}
    for v in VERT:
        pairs = [
            (r["target"], p) for r, p in zip(rows, predictions) if r["vertical"] == v
        ]
        P = sum(p != "NONE" for t, p in pairs)
        T = sum(t != "NONE" for t, p in pairs)
        C = sum(t == p != "NONE" for t, p in pairs)
        stats[v] = dict(
            P=P,
            T=T,
            C=C,
            precision=C / max(1, P),
            recall=C / max(1, T),
            f1=2 * C / max(1, P + T),
        )
    return dict(macro=sum(d["f1"] for d in stats.values()) / 4, **stats)


def validate(path, rows):
    with path.open(encoding="utf8", newline="") as f:
        rd = csv.reader(f)
        if next(rd) != ["chat_id", "target_price"]:
            raise ValueError("header")
        pairs = list(rd)
    lookup = {r["chat_id"]: r for r in rows}
    if len(lookup) != len(rows) or Counter(k for k, p in pairs) != Counter(
        lookup.keys()
    ):
        raise ValueError("IDs")
    for k, p in pairs:
        if (
            not p
            or p.strip() != p
            or (
                p != "NONE"
                and not any(
                    p in m["text"] and not m["side"] for m in lookup[k]["messages"]
                )
            )
        ):
            raise ValueError((k, p))
    return dict(pairs)


def submit(path, rows, pred):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "target_price"])
        w.writerows((r["chat_id"], p) for r, p in zip(rows, pred, strict=True))
    validate(tmp, rows)
    tmp.replace(path)
