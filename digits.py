"""Pictures of handwritten digits and three small models around them.

The pictures come with scikit-learn: 1,797 digits that real people wrote, 8 x 8 pixels,
grey values from 0 to 1. Nothing is downloaded.
"""
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
CODE = 12   # every picture is squeezed into 12 numbers

_X, _y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(_X / 16, _y, test_size=0.3, random_state=0, stratify=_y)

# 1. The network to explain: which digit is it?
network = MLPClassifier(hidden_layer_sizes=(64,), alpha=0.01, max_iter=300, random_state=0).fit(X_train, y_train)

# 2. The generator: an autoencoder that squeezes a picture into 12 numbers and draws it again.
_auto = MLPRegressor(hidden_layer_sizes=(100, CODE, 100), activation="tanh", learning_rate_init=0.002, batch_size=64,
                     max_iter=400, n_iter_no_change=20, tol=1e-6, random_state=0).fit(X_train, X_train)

# 3. The judge: another kind of model. The search never sees it, so it is an independent opinion.
judge = SVC(C=10).fit(X_train, y_train)


def encode(pictures):
    """Pictures (n x 64) to codes (n x 12)."""
    a = np.atleast_2d(pictures)
    for w, b in list(zip(_auto.coefs_, _auto.intercepts_))[:2]:
        a = np.tanh(a @ w + b)
    return a


def draw(codes):
    """Codes (n x 12) to pictures (n x 64)."""
    a = np.tanh(np.atleast_2d(codes) @ _auto.coefs_[2] + _auto.intercepts_[2])
    return np.clip(a @ _auto.coefs_[3] + _auto.intercepts_[3], 0, 1)


def chance(pictures, digit):
    """How sure the network is, from 0 to 1, that each picture shows this digit."""
    return network.predict_proba(np.atleast_2d(pictures))[:, digit]


def show(pictures, titles=None):
    pictures = np.atleast_2d(pictures)
    fig, axes = plt.subplots(1, len(pictures), figsize=(1.7 * len(pictures), 2.1), squeeze=False)
    for i, ax in enumerate(axes[0]):
        ax.imshow(pictures[i].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title("" if titles is None else titles[i], fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
