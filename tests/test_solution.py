"""Synthetic examples only. Run with python -m unittest discover -s tests -v."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import apply_review
from core import VERT, metrics, submit, validate
from final import restore
from policy import irrelevant
from prices import magnitude, spans
from signals import revise


def chat(text, seller=""):
    return {"chat_id": "007", "messages": [
        {"text": seller, "side": True}, {"text": text, "side": False}
    ]}


class PriceTests(unittest.TestCase):
    def test_exact_text(self):
        for text, expected in [
            ("За 12,5к заберу", ["12,5к"]),
            ("До 10-12 тыс", ["10", "12 тыс"]),
            ("Есть 1 200 руб", ["1 200 руб"]),
            ("За 7К?", ["7К"]),
        ]:
            with self.subTest(text=text):
                self.assertEqual([text[a:b] for a, b, _ in spans(text)], expected)

    def test_magnitude(self):
        self.assertGreater(magnitude("12,5", "к"), magnitude("11 900", "руб"))

    def test_seller_only(self):
        self.assertIsNone(restore("4000", chat("Дорого", "Сделаю за 4000")))

    def test_restore_spacing(self):
        self.assertEqual(restore("5 тыс", chat("Есть 5  ТЫС")), "5  ТЫС")

    def test_wrong_role(self):
        for text in ("Скидка 500", "Доплата 500", "500 на доставку"):
            with self.subTest(text=text):
                self.assertEqual(revise(chat(text), "500", 0.8, "500"), "NONE")
        self.assertTrue(irrelevant("Раньше купил за", "рублей"))

    def test_explicit_bid(self):
        self.assertEqual(revise(chat("Заберу за 900"), "900", 0.3, "NONE"), "900")


class PipelineTests(unittest.TestCase):
    def test_macro_exact(self):
        rows = [{"vertical": v, "target": "12к"} for v in VERT]
        rows.append({"vertical": "Goods", "target": "NONE"})
        score = metrics(rows, ["12000", "12к", "12к", "12к", "NONE"])
        self.assertEqual(score["macro"], 0.75)
        self.assertEqual([score["Goods"][k] for k in "PTC"], [1, 1, 0])

    def test_csv_quotes_and_id(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            rows = [chat("Бюджет 12,5к")]
            submit(path, rows, ["12,5к"])
            self.assertIn('007,"12,5к"', path.read_text(encoding="utf8"))
            self.assertEqual(validate(path, rows), {"007": "12,5к"})

    def test_invalid_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            for body in ("007,", "7,NONE", "007,NONE\n007,NONE", "007,700"):
                path.write_text("chat_id,target_price\n" + body, encoding="utf8")
                with self.assertRaises(ValueError):
                    validate(path, [chat("Нет", "700")])

    def test_review_guard(self):
        original = ["12"]
        self.assertEqual(apply_review(original, {"0": ["12", "NONE"]}), ["NONE"])
        self.assertEqual(original, ["12"])
        with self.assertRaises(ValueError):
            apply_review(original, {"0": ["13", "NONE"]})
