"""Run: python test_evolve.py"""
import numpy as np
from digits import X_test, X_train, y_train, chance, draw, encode, judge
from evolve import STRENGTH, evolve, mix, mutate, score, survive, three_answers

start = draw(encode(X_test[58]))[0]      # a 3


def test_closer_pictures_score_better():
    nines = X_train[y_train == 9]
    nines = nines[chance(nines, 9) > 0.99]
    order = np.argsort(abs(nines - start).mean(axis=1))
    unchanged, near, far = score(np.array([start, nines[order[0]], nines[order[-1]]]), start, 9)
    assert near < far and near < unchanged


def test_mutate_leaves_the_parents_alone():
    before = np.zeros((500, 12))
    after = mutate(before, np.random.default_rng(0))
    assert not before.any() and abs(after.std() - STRENGTH) < 0.02 and abs(after.mean()) < 0.02


def test_children_have_two_parents():
    parents = np.repeat(np.arange(200.0)[:, None], 12, axis=1)
    children = mix(parents, np.random.default_rng(0))
    assert np.isin(children, parents).all()
    assert max(len(np.unique(child)) for child in children) == 2
    assert 0.4 < (children == parents).mean() < 0.6


def test_the_best_survive():
    survivors, scores = survive(np.array([[1.0], [2.0], [3.0]]), np.array([0.5, 0.1, 0.9]),
                                np.array([[4.0], [5.0], [6.0]]), np.array([0.3, 0.8, 0.05]))
    assert survivors.ravel().tolist() == [6, 2, 4] and scores.tolist() == [0.05, 0.1, 0.3]


def test_a_3_becomes_a_9():
    answer = evolve(encode(start), draw, start, 9)
    assert chance(start, 9)[0] < 0.5 < chance(answer, 9)[0]
    assert judge.predict(answer[None])[0] == 9
    assert np.array_equal(answer, evolve(encode(start), draw, start, 9))      # same seed, same answer


def test_three_answers_are_different():
    three = three_answers(encode(start), draw, start, 9)
    assert (chance(three, 9) > 0.5).all() and len(np.unique(three, axis=0)) == 3


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("OK", name)
