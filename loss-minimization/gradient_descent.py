"""Gradient descent for a single neuron: a linear fit, and the same neuron with a ReLU on its output.

    python3 gradient_descent.py

Needs numpy and matplotlib. Writes linear_wall.png and relu_clamped.png (each has the data with
the fit on the left and the loss against epoch on the right) and prints the first 5 updates,
which are the same numbers as the spreadsheet (make_spreadsheet.py).

Loss used everywhere:  L = 1/(2N) * sum (y - a)^2.  The 1/2 cancels the 2 from the derivative of
the square, so the gradients have no factor of 2 (this is what the spreadsheet and the notes use).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ the neuron ----
def relu(z):
    return np.maximum(z, 0.0)


def relu_slope(z):
    """ReLU'(z): 1 where z >= 0, 0 where z < 0 (same convention as the notes)."""
    return (z >= 0).astype(float)


def gradient_descent(x, y, lr, epochs, m=0.0, b=0.0, use_relu=False):
    """Fit a = f(m*x + b) to y, where f is the identity or ReLU.

    Returns a list of (epoch, m, b, loss, number of active points) for epochs 0..epochs.
    """
    history = []
    for epoch in range(epochs + 1):
        z = m * x + b                                  # 1. forward: weighted input
        a = relu(z) if use_relu else z                 #    forward: activation
        loss = 0.5 * np.mean((y - a) ** 2)             # 2. loss
        active = relu_slope(z) if use_relu else np.ones_like(z)
        history.append((epoch, m, b, loss, int(active.sum())))
        delta = -(y - a) * active                      # 3. dL/dz for each point:  dL/da * da/dz
        dm = np.mean(delta * x)                        #    dL/dm = mean( dL/dz * dz/dm ),  dz/dm = x
        db = np.mean(delta)                            #    dL/db = mean( dL/dz * dz/db ),  dz/db = 1
        m -= lr * dm                                   # 4. step downhill
        b -= lr * db
    return history


# ------------------------------------------------------------------------ data ----
# Wall data (distance to the wall against the reading). Same numbers as the notes.
X_WALL = np.array([6, 6, 7, 7, 7, 8, 8, 9, 10, 10] + [11] * 14, dtype=float)
Y_WALL = np.array([32.5, 29.5, 25, 23, 21.5, 21, 20, 19, 17, 15.5,
                   15.5, 12, 12, 9.5, 7.5, 6, 4.5, 3.5, 3, 2, 2, 1, 1, 1])

# Illustrative data for the ReLU case (made up, not measured): a quantity that falls with x and
# cannot go below zero, so the data is flat at 0 on the right. The wall data never gets below 1,
# so a ReLU on it never switches off and gives the same fit as the straight line.
X_CLAMP = np.arange(13, dtype=float)
Y_CLAMP = np.array([12.3, 9.8, 8.1, 6.2, 3.9, 2.2, 0.1, 0, 0, 0, 0, 0, 0])


def run(name, x, y, lr, epochs, use_relu, x_label, y_label, title):
    shift = x.mean() if name == "linear" else 6.0       # centre x (see the notes: converges much faster)
    xc = x - shift
    hist = gradient_descent(xc, y, lr, epochs, use_relu=use_relu)
    _, m, b, loss, _ = hist[-1]

    print(f"\n=== {title} ===")
    print(f"learning rate {lr}, {epochs} epochs, x centred by subtracting {shift:.4f}")
    print("epoch        m          b        loss   active points")
    for e, mm, bb, ll, act in hist[:6]:
        print(f"{e:5d} {mm:10.4f} {bb:10.4f} {ll:11.4f} {act:6d}")
    print(f"final m = {m:.4f}, b = {b:.4f} (centred), loss = {loss:.4f}")
    print(f"in the original x:  z = {m:.4f} * x + {b - m * shift:.4f}")

    xs = np.linspace(x.min() - 0.5, x.max() + 0.5, 200)
    z = m * (xs - shift) + b
    fit = relu(z) if use_relu else z
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.scatter(x, y, color="#1f6feb", zorder=3, label="data")
    ax1.plot(xs, fit, color="#d9480f", lw=2.2,
             label=f"fit: ReLU({m:.2f}(x − {shift:.0f}) + {b:.2f})" if use_relu else
             f"fit: y = {m:.2f}(x − {shift:.2f}) + {b:.2f}")
    if use_relu:
        ax1.plot(xs, np.polyval(np.polyfit(x, y, 1), xs), color="#868e96", ls="--", lw=1.5,
                 label="straight line (no ReLU)")
    ax1.set(xlabel=x_label, ylabel=y_label, title="Data and fit")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.semilogy([h[0] for h in hist], [max(h[3], 1e-12) for h in hist], color="#2b8a3e", lw=2)
    ax2.set(xlabel="epoch", ylabel="loss  (½ · mean squared error, log scale)", title="Loss against epoch")
    ax2.grid(alpha=0.3, which="both")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(HERE / ("linear_wall.png" if name == "linear" else "relu_clamped.png"), dpi=150)
    plt.close(fig)
    return hist


if __name__ == "__main__":
    h = run("linear", X_WALL, Y_WALL, lr=0.05, epochs=200, use_relu=False,
            x_label="x (wall data input)", y_label="y (wall data reading)",
            title="Single neuron, no activation: linear fit to the wall data")
    check = np.polyfit(X_WALL, Y_WALL, 1)
    print(f"closed-form least squares (np.polyfit): slope {check[0]:.4f}, intercept {check[1]:.4f}")

    run("relu", X_CLAMP, Y_CLAMP, lr=0.05, epochs=300, use_relu=True,
        x_label="x", y_label="y",
        title="Single neuron with ReLU: fit to data that cannot go below zero")
