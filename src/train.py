import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import pickle
import sys
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from catboost import CatBoostClassifier
from core import read, ROOT

OUT = ROOT / "experiments"


def load(name):
    with (OUT / f"{name}.pkl").open("rb") as f:
        return pickle.load(f)


def groups(rows):
    # Join dialogues by either ID or equivalent normalized transcript.
    parent = list(range(len(rows)))
    seen = {}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, r in enumerate(rows):
        txt = "|".join(
            str(int(m["side"])) + " " + " ".join(m["text"].lower().split())
            for m in r["messages"]
        )
        for key in [("id", r["chat_id"]), ("text", txt)]:
            parent[find(i)] = find(seen.setdefault(key, i))
    return np.array([find(i) for i in range(len(rows))])


def text_matrix(d, itr, ite):
    train = []
    test = []
    for field, w, grams in [("local", 1.7, (2, 5)), ("context", 1, (3, 5))]:
        vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=grams,
            min_df=5,
            max_features=40000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        train.append(vec.fit_transform(d[field][itr]) * w)
        test.append(vec.transform(d[field][ite]) * w)
    num = np.arcsinh(d["x"])
    num = num / np.maximum(np.std(num[itr], axis=0), 0.35) * 0.12
    return (
        hstack(train + [csr_matrix(num[itr])], format="csr"),
        hstack(test + [csr_matrix(num[ite])], format="csr"),
    )


def run(mode):
    rows = read("train")
    names = ["train", "val", "test"]
    data = [load(n) for n in names]
    size = [len(d["y"]) for d in data]
    d = {
        k: np.concatenate([item[k] for item in data])
        for k in ["x", "y", "local", "context"]
    }
    ids = data[0]["g"]
    n = size[0]
    if mode == "cv":
        labels = [r["vertical"] + str(r["target"] == "NONE") for r in rows]
        fold_iter = StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
            rows, labels, groups(rows)
        )
        folds = [
            (np.flatnonzero(np.isin(ids, a)), np.flatnonzero(np.isin(ids, b)))
            for a, b in fold_iter
        ]
    elif mode == "val":
        folds = [(np.arange(n), np.arange(n, n + size[1]))]
    elif mode == "test":
        n += size[1]
        folds = [(np.arange(n), np.arange(n, len(d["y"])))]
    pred = np.zeros((len(d["y"]), 3))
    for k, (itr, ite) in enumerate(folds):
        for j, depth in enumerate([6, 8]):
            m = CatBoostClassifier(
                iterations=390 if j == 0 else 310,
                depth=depth,
                learning_rate=0.095,
                l2_leaf_reg=3.0,
                random_seed=24 + j * 7,
                verbose=False,
                allow_writing_files=False,
                thread_count=4,
            )
            m.fit(d["x"][itr], d["y"][itr])
            pred[ite, j] = m.predict_proba(d["x"][ite], thread_count=3)[:, 1]
        print(mode, k, "trees ready", flush=True)
        a, b = text_matrix(d, itr, ite)
        clf = LogisticRegression(
            C=4, solver="liblinear", max_iter=150, random_state=42, tol=0.0005
        )
        clf.fit(a, d["y"][itr])
        pred[ite, 2] = clf.predict_proba(b)[:, 1]
        del a, b
        print(mode, k, "linear ready", flush=True)
    sl = {
        "cv": slice(0, size[0]),
        "val": slice(size[0], sum(size[:2])),
        "test": slice(n, None),
    }[mode]
    np.save(OUT / (mode + ".npy"), pred[sl])


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["cv", "val", "test"]:
        run(mode)
