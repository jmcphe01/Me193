import numpy as np
import matplotlib.pyplot as plt

# V data (Anna's code: y = 2*|x - 60| + noise, x from 20 to 100), 21 points so it fits in a spreadsheet
x = np.arange(20, 101, 4.0)
y = np.round(2 * np.abs(x - 60) + np.random.default_rng(0).normal(0, 2, len(x)), 1)
xc = x - 60                                   # centre x on the mean (60)

lr = 0.001
epochs = 3000
m1, b1, m2, b2 = 1.0, 1.0, -1.0, 1.0          # starting guess

def model(xc, m1, b1, m2, b2):
    return np.maximum(m1 * xc + b1, 0) + np.maximum(m2 * xc + b2, 0)

loss_list = []
saved = {}
for epoch in range(epochs + 1):
    z1 = m1 * xc + b1
    z2 = m2 * xc + b2
    guess = np.maximum(z1, 0) + np.maximum(z2, 0)
    loss = 0.5 * np.mean((y - guess) ** 2)
    loss_list.append(loss)
    if epoch <= 5:
        print(epoch, round(m1, 4), round(b1, 4), round(m2, 4), round(b2, 4), round(loss, 4))
    if epoch == 5:
        saved = (m1, b1, m2, b2)
    db1 = -(y - guess) * (z1 >= 0)            # dLoss/db for each point, neuron 1
    dm1 = db1 * xc
    db2 = -(y - guess) * (z2 >= 0)
    dm2 = db2 * xc
    m1 -= lr * np.mean(dm1)
    b1 -= lr * np.mean(db1)
    m2 -= lr * np.mean(dm2)
    b2 -= lr * np.mean(db2)

print("final", round(m1, 4), round(b1, 4), round(m2, 4), round(b2, 4), round(loss_list[-1], 4))

xs = np.linspace(20, 100, 200) - 60
plt.figure()
plt.scatter(x, y, label="data")
plt.plot(xs + 60, model(xs, *saved), "--", label="after 5 epochs (spreadsheet)")
plt.plot(xs + 60, model(xs, m1, b1, m2, b2), label=f"after {epochs} epochs")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.savefig("v_fit_data.png", dpi=150)

plt.figure()
plt.plot(loss_list)
plt.yscale("log")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.savefig("v_fit_loss.png", dpi=150)
