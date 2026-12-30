# What would have to change in this picture?

A neural network looks at a handwritten 4. What is the smallest change that makes it say 9? Such an answer is called a counterfactual explanation. This project looks for it with a small evolutionary algorithm.

![The start is a 4. With the pixels changed directly the network says 9, but the judge still says 4. With the 12 numbers changed both say 9.](what_would_change.svg)

There are three models:

- the **network** that is explained
- a **generator** (an autoencoder) that draws a digit from 12 numbers
- a **judge**, another kind of model that the search never sees. It shows if the new picture really looks like a 9, or if the network was only fooled.

## What came out

Five ways to search, on 100 test pictures. Every way may look at the same number of candidates.

| Way to search | Network says the target | Judge agrees | Change per pixel | Distance to a real picture |
|---|---|---|---|---|
| Pixels, random | 100% | 75% | 0.171 | 0.182 |
| Pixels, evolution | 98% | 87% | 0.106 | 0.134 |
| 12 numbers, random | 100% | 95% | 0.110 | 0.110 |
| **12 numbers, evolution** | 100% | **94%** | **0.092** | **0.107** |
| 12 numbers, evolution without mixing | 96% | 91% | 0.088 | 0.107 |

- **The generator matters most.** If you change the pixels directly, the network is often only fooled. If you change the 12 numbers, the judge nearly always agrees.
- **Evolution finds smaller changes than guessing**, 16% smaller here.
- **Mixing two parents hardly helps.** My guess is that tossing a coin for every number breaks up numbers that belong together. Algorithms like [GOMEA](https://doi.org/10.1145/2001576.2001661) learn which ones belong together, and that is what I want to try next.

Four more runs with other random starts and other pictures say the same. With evolution on the 12 numbers the judge agreed with 93% to 97% of the answers, and on the pixels with 76% to 85%.

## Run it

    pip install numpy pandas matplotlib scikit-learn
    python evolve.py
    python compare.py
    python test_evolve.py

The digits are real handwriting and come with scikit-learn, 8 by 8 pixels.

| File | What it does |
|---|---|
| `digits.py` | the pictures and the three models |
| `evolve.py` | the evolution, and a function that finds three different answers |
| `compare.py` | the table above |
| `test_evolve.py` | checks every step |
| `picture.py` | the picture above |

## What it leaves out

Digits are easy to check, because everybody can see if a 9 is a real 9. With medical images only a specialist can. And the generator only knows what was in its training data, so it could also invent something.

## How it was made

I made this with an AI assistant. It prepared the models, the tests and the comparison, and I completed the evolution and the three different answers.

Ziad Abdelazim, December 2026
