from core import read, ROOT
from features import build
import pickle


if __name__ == "__main__":

    (ROOT / "experiments").mkdir(exist_ok=True)
    for name in ["train", "val", "test"]:
        d = build(read(name))
        print(name, d["x"].shape, flush=True)
        with (ROOT / "experiments" / f"{name}.pkl").open("wb") as f:
            pickle.dump(d, f, protocol=5)
