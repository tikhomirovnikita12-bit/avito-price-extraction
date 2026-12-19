"""Produce a private Kaggle input with no chat IDs, only marked candidate windows."""

import json, re, csv
from pathlib import Path
from core import read, ROOT
from prices import spans, clean

WORK = ROOT / "experiments" / "kaggle"


def norm(t):
    t = " ".join(clean(t).split())
    t = re.sub(r"https?://\S+|\S+@\S+|(?:\+?\d[\s()\-]*){10,}", " ... ", t)
    return t


def examples(r):
    ms = r["messages"]
    texts = [norm(m["text"]) for m in ms]
    for i, m in enumerate(ms):
        if m["side"]:
            continue
        txt = m["text"]
        for a, b, n in spans(txt):
            before = norm(txt[:a])[-145:]
            after = norm(txt[b:])[:130]
            prev = " ".join(
                ("П: " if not ms[k]["side"] else "С: ") + texts[k]
                for k in range(max(0, i - 3), i)
            )[-120:]
            nxt = " ".join(
                ("П: " if not ms[k]["side"] else "С: ") + texts[k]
                for k in range(i + 1, min(i + 4, len(ms)))
            )[:145]
            price = txt[a:b]
            context = f"{r['vertical']} П: {before} << {norm(price)} >> {after} | после: {nxt} | до: {prev}"
            yield int(r.get("target") == price), context


if __name__ == "__main__":
    dest = WORK / "dataset"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "windows.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "label", "text"])
        for split in ["train", "val", "test"]:
            count = 0
            for row in read(split):
                for y, s in examples(row):
                    writer.writerow([split, y if split != "test" else -1, s])
                    count += 1
            print(split, count)
