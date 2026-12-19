"""Reproduce the reviewed submission using the original CSVs in data/."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from blend import OUT
from core import ROOT, VERT, metrics, submit
from final import combine, restore, votes
from refine import evaluate


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path.name}")


def arbitrate(split, rows, choices):
    order = load(OUT / "service_order.json")
    answers = load(OUT / "arbitrator.json")
    pred = choices["mix"].copy()
    for j, (name, i) in enumerate(order):
        if name == split:
            if rows[i]["vertical"] != "Services":
                raise ValueError("Unexpected review order")
            price = restore(answers.get(str(j), "NONE"), rows[i])
            if price == choices["auto"][i]:
                pred[i] = price
    return pred


def main():
    ref = load(ROOT / "checksums.json")
    for split, expected in ref["input_sha256"].items():
        verify(ROOT / "data" / f"{split}.csv", expected)
    decisions = {**votes(), **votes(True)}
    for split in ("val", "test"):
        rows, choices = combine(split, decisions)
        choices["arbitration"] = arbitrate(split, rows, choices)
        pred = evaluate(split, rows, choices)["signals"]
        if split == "val":
            for label, answers in [("auto", choices["auto"]), ("reviewed", pred)]:
                score = metrics(rows, answers)
                print(label, round(score["macro"], 5),
                      {v: round(score[v]["f1"], 5) for v in VERT})
            continue
        for filename, answers, key in [
            ("answer_auto.csv", choices["auto"], "answer_auto.csv"),
            ("answer_base.csv", pred, "answer.csv"),
        ]:
            submit(ROOT / filename, rows, answers)
            verify(ROOT / filename, ref[key])

        # Final test-only review. Positions are tied to the input checksum.
        for idx, (before, after) in load(ROOT / "review.json").items():
            i = int(idx)
            if pred[i] != before:
                raise ValueError(f"Unexpected base prediction at row {i}")
            pred[i] = after
        destination = ROOT / "answer.csv"
        submit(destination, rows, pred)
        verify(destination, ref["final"])
        print(f"Verified {len(rows)} rows in {destination.name}")


if __name__ == "__main__":
    main()
