"""Five ways to search, on 100 test pictures. The target is always the second choice of the network.

    python compare.py        the table in the README
    python compare.py 1      the same with another random start and other pictures (also 2, 3, 4, ...)

Every way may look at the same number of candidates. pixels: change the 64 pixels directly.
codes: change the 12 numbers behind the picture, and the generator draws it.
"""
import sys
import numpy as np
import pandas as pd
from digits import X_test, X_train, y_train, chance, draw, encode, judge, network
from evolve import ROUNDS, SIZE, evolve, score


def pixels(p):
    return np.clip(p, 0, 1)


def guess(first, paint, start, target, strength, seed):
    """Random search: many candidates at once, take the best."""
    noise = np.random.default_rng(seed).normal(0, strength, (SIZE * (ROUNDS + 1), first.shape[1]))
    pictures = paint(first + noise)
    return pictures[np.argmin(score(pictures, start, target))]


# The strength of the random search is the one that worked best out of several.
WAYS = {
    "pixels, random": lambda s, t, seed: guess(s[None], pixels, s, t, 0.4, seed),
    "pixels, evolution": lambda s, t, seed: evolve(s[None], pixels, s, t, seed),
    "codes, random": lambda s, t, seed: guess(encode(s), draw, s, t, 0.3, seed),
    "codes, evolution": lambda s, t, seed: evolve(encode(s), draw, s, t, seed),
    "codes, evolution, no mixing": lambda s, t, seed: evolve(encode(s), draw, s, t, seed, mixing=False),
}


def compare(seed=0, how_many=100):
    rows = np.random.default_rng(seed + 1).choice(len(X_test), how_many, replace=False)
    table = {}
    for name, way in WAYS.items():
        results = []
        for start in draw(encode(X_test[rows])):
            target = np.argsort(network.predict_proba(start[None])[0])[-2]
            answer = way(start, target, seed)
            results.append((chance(answer, target)[0] > 0.5,                                 # does the network say the target?
                            judge.predict(answer[None])[0] == target,                        # does the judge agree?
                            abs(answer - start).mean(),                                      # how much changed?
                            abs(X_train[y_train == target] - answer).mean(axis=1).min()))    # how far is the nearest real picture?
        table[name] = np.mean(results, axis=0)
    return pd.DataFrame(table, index=["network", "judge", "change", "to real"]).T.round(3)


if __name__ == "__main__":
    print(compare(int(sys.argv[1]) if len(sys.argv) > 1 else 0))
