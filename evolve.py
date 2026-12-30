"""What would have to change in this picture, so that the network says another digit?

An evolutionary algorithm looks for the smallest change. Run it to see a 3 turn into a 9:

    python evolve.py
"""
import numpy as np
from digits import X_test, chance, draw, encode, judge, show

CHANGE_WEIGHT = 1.0      # how much the change counts compared with the chance
STRENGTH = 0.15          # size of the random changes
SIZE, ROUNDS = 40, 50


def score(pictures, start, target):
    """One number per picture, lower is better: the network should say the target, and little should change."""
    change = abs(pictures - start).mean(axis=1)
    return (1 - chance(pictures, target)) + CHANGE_WEIGHT * change


def mutate(codes, rng):
    return codes + rng.normal(0, STRENGTH, codes.shape)


def mix(codes, rng):
    """Every child takes each value from its own parent or from a random partner."""
    partners = codes[rng.permutation(len(codes))]
    coins = rng.random(codes.shape) < 0.5
    return np.where(coins, codes, partners)


def survive(parents, parent_scores, children, child_scores):
    everyone = np.vstack([parents, children])
    scores = np.concatenate([parent_scores, child_scores])
    best = np.argsort(scores)[:len(parents)]
    return everyone[best], scores[best]


def evolve(first, paint, start, target, seed=0, mixing=True):
    """first: the code of the start picture (one row). paint: turns codes into pictures."""
    rng = np.random.default_rng(seed)
    parents = mutate(np.repeat(first, SIZE, axis=0), rng)
    scores = score(paint(parents), start, target)
    for _ in range(ROUNDS):
        children = mutate(mix(parents, rng) if mixing else parents, rng)
        child_scores = score(paint(children), start, target)
        parents, scores = survive(parents, scores, children, child_scores)
    return paint(parents[:1])[0]


def three_answers(first, paint, start, target):
    """The best of ten answers, and two that are as far as possible from the ones already chosen."""
    answers = np.array([evolve(first, paint, start, target, seed) for seed in range(10)])
    chosen = [np.argmin(score(answers, start, target))]
    for _ in range(2):
        # distance from every answer to its nearest chosen one (0 for the chosen ones themselves)
        distance = np.min([abs(answers - answers[i]).mean(axis=1) for i in chosen], axis=0)
        chosen.append(np.argmax(distance))
    return answers[chosen]


if __name__ == "__main__":
    start = draw(encode(X_test[58]))[0]      # a 3, drawn by the generator
    answer = evolve(encode(start), draw, start, 9)
    print(f"The network is {chance(start, 9)[0]:.0%} sure that the start is a 9, and {chance(answer, 9)[0]:.0%} after the change.")
    print("The judge sees a", judge.predict(answer[None])[0])
    three = three_answers(encode(start), draw, start, 9)
    show([start, answer, abs(answer - start), *three], ["start", "answer", "what changed", "first of three", "second", "third"])
