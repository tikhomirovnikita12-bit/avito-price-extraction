"""Reproduce the reviewed submission using the original CSVs in data/."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from blend import OUT, automatic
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


def check_inputs():
    ref = load(ROOT / "checksums.json")
    for split, expected in ref["input_sha256"].items():
        verify(ROOT / "data" / f"{split}.csv", expected)
    return ref


def predict(split):
    """Return successive stages before the test-only review."""
    decisions = {**votes(), **votes(True)}
    rows, choices = combine(split, decisions)
    choices["arbitration"] = arbitrate(split, rows, choices)
    choices.update(evaluate(split, rows, choices))
    return rows, choices


def apply_review(pred, changes):
    result = pred.copy()
    for idx, (before, after) in changes.items():
        i = int(idx)
        if not 0 <= i < len(result) or result[i] != before:
            raise ValueError(f"Unexpected base prediction at row {i}")
        result[i] = after
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--automatic", action="store_true",
                      help="Build answer_auto.csv using cached scores only")
    mode.add_argument("--evaluate", action="store_true",
                      help="Report validation metrics without writing CSVs")
    mode.add_argument("--new-scores", action="store_true",
                      help="Use locally rebuilt scores without submission checksums")
    args = parser.parse_args()
    if args.new_scores:
        rows, _, pred = automatic("test")
        path = ROOT / "new_predictions.csv"
        submit(path, rows, pred)
        print(f"Wrote {len(rows)} rows to {path.name} without reference checksums")
        return

    ref = check_inputs()

    if args.automatic:
        rows, _, pred = automatic("test")
        path = ROOT / "answer_auto.csv"
        submit(path, rows, pred)
        verify(path, ref[path.name])
        print(f"Verified {len(rows)} rows in {path.name}")
        return

    rows, choices = predict("val")
    print("val", "macro", *VERT)
    for stage in ("auto", "arbitration", "refined", "signals"):
        score = metrics(rows, choices[stage])
        print(stage, round(score["macro"], 5),
              *(round(score[v]["f1"], 5) for v in VERT))
    if args.evaluate:
        return

    rows, choices = predict("test")
    pred = choices["signals"]
    for filename, answers, key in [
        ("answer_auto.csv", choices["auto"], "answer_auto.csv"),
        ("answer_base.csv", pred, "answer.csv"),
    ]:
        submit(ROOT / filename, rows, answers)
        verify(ROOT / filename, ref[key])

    final = apply_review(pred, load(ROOT / "review.json"))
    destination = ROOT / "answer.csv"
    submit(destination, rows, final)
    verify(destination, ref["final"])
    print(f"Verified {len(rows)} rows in {destination.name}")


if __name__ == "__main__":
    main()
