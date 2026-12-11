# Fitting the V data with gradient descent

*(Insert the picture of the V data from Anna's code here.)*

## The data

Anna's "V" example is $y = 2\,|x - 60| + \text{noise}$ for $x$ from 20 to 100, with noise of standard deviation 2. Her page draws 120 random points. I use the same formula with 21 evenly spaced points (4 apart, fixed noise) so the spreadsheet fits on a screen.

## Gradient descent in plain words

Fitting a model means choosing its parameters (here slopes $m$ and offsets $b$) so that its output is close to the data. "Close" is one number, the **loss**: half the mean squared error. This is the same quantity as in least squares.

Gradient descent finds the parameters by repeating four steps:

1. Compute the model output at the current parameters.
2. Compute the loss.
3. Compute how much the loss changes per unit change of each parameter. This is the partial derivative of the loss, the slope of the loss surface.
4. Move each parameter a small step in the direction that lowers the loss. The step size is set by the **learning rate** $\alpha$.

One pass over all the data is an **epoch**. The loss falls each epoch, and the parameters settle where those slopes are zero. For a straight line, setting the derivatives to zero can be solved directly (least squares). Gradient descent reaches the same answer by iteration, and it also works for models like the V below, where the algebra has no direct solution.

## The math

**One unit.** A unit computes a weighted input from the position $\hat{x} = x - 60$ (the data's mean, so $x$ is measured from the middle of the data):

$$z = m\,\hat{x} + b$$

**Loss.** For $N$ data points with model output $\hat{y}_i$:

$$L = \frac{1}{2N}\sum_{i=1}^{N}\left(y_i - \hat{y}_i\right)^2$$

The $\tfrac12$ cancels the 2 from differentiating the square, so the gradients have no factor of 2.

**A single unit with no activation** ($\hat{y} = z$). The chain rule gives the slope of the loss for each parameter:

$$\frac{\partial L}{\partial m} = -\frac{1}{N}\sum_i \left(y_i - \hat{y}_i\right)\hat{x}_i \qquad\qquad \frac{\partial L}{\partial b} = -\frac{1}{N}\sum_i \left(y_i - \hat{y}_i\right)$$

**Update rule** (step against the slope):

$$m \leftarrow m - \alpha\,\frac{\partial L}{\partial m} \qquad\qquad b \leftarrow b - \alpha\,\frac{\partial L}{\partial b}$$

**A ReLU activation.** ReLU passes a positive value through and sets a negative value to zero:

$$a = \max(0, z) \qquad\qquad \operatorname{ReLU}'(z) = \begin{cases} 1 & z \ge 0 \\ 0 & z < 0 \end{cases}$$

With $\hat{y} = a$, the chain rule has one more factor, $\partial a/\partial z = \operatorname{ReLU}'(z)$:

$$\frac{\partial L}{\partial m} = -\frac{1}{N}\sum_i \left(y_i - \hat{y}_i\right)\operatorname{ReLU}'(z_i)\,\hat{x}_i \qquad\qquad \frac{\partial L}{\partial b} = -\frac{1}{N}\sum_i \left(y_i - \hat{y}_i\right)\operatorname{ReLU}'(z_i)$$

A point where $z < 0$ contributes nothing to that unit's update. The update rule is the same as above.

**The V model.** A single unit gives a straight line, or one ramp with a ReLU. A V is two ramps, one going down and one going up, so the model adds two ReLU units:

$$\hat{y} = \max(0,\, m_1\hat{x} + b_1) + \max(0,\, m_2\hat{x} + b_2)$$

Because the output is the plain sum of the two units, $\partial\hat{y}/\partial a_k = 1$, and each unit $k = 1, 2$ has the same gradient as the ReLU case above, with $\hat{y}$ now the sum of both:

$$\frac{\partial L}{\partial m_k} = -\frac{1}{N}\sum_i \left(y_i - \hat{y}_i\right)\operatorname{ReLU}'(z_{k,i})\,\hat{x}_i \qquad\qquad \frac{\partial L}{\partial b_k} = -\frac{1}{N}\sum_i \left(y_i - \hat{y}_i\right)\operatorname{ReLU}'(z_{k,i})$$

$$m_k \leftarrow m_k - \alpha\,\frac{\partial L}{\partial m_k} \qquad\qquad b_k \leftarrow b_k - \alpha\,\frac{\partial L}{\partial b_k}$$

The best straight line through this data has loss 313. The two-ramp model reaches 1.4.

Two choices in the setup:

- **Different starting guesses.** Both units start at $b = 1$, but $m_1 = +1$ and $m_2 = -1$. Two identical units would get identical gradients every epoch and stay identical, so they would never split into a down ramp and an up ramp.
- **Learning rate $\alpha = 0.001$.** Because $\hat{x}$ goes up to $\pm 40$, a small change in $m$ moves the output a lot, so the rate has to be small. 0.004 still converges, and 0.01 makes the loss grow instead of shrink (it reaches about $10^{259}$ after 200 epochs).

## The spreadsheet (5 iterations on m and b)

File: `v_fit_5_iterations.xlsx`. It follows the layout of the example sheet: one column per data point, and one block per epoch.

- Rows 1 to 3: $x$, $x - 60$ and $y$. Cell B4 is the learning rate.
- Each block starts with the epoch number and the four parameters $m_1, b_1, m_2, b_2$ (epoch 0 is the starting guess $1, 1, -1, 1$).
- Below the parameters: $z_1$, $z_2$, the model output ("guess"), the per-point slopes `db1`, `dm1`, `db2`, `dm2`, and the loss.
- The parameters in the next block are `previous − learning rate × AVERAGE(slope row)`, e.g. `m1 = m1_previous − B4 × AVERAGE(dm1 row)`.

Epochs 0 to 5:

| Epoch | m1 | b1 | m2 | b2 | Loss |
|---|---|---|---|---|---|
| 0 | 1 | 1 | -1 | 1 | 275.455 |
| 1 | 1.2797 | 1.0095 | -1.2866 | 1.0099 | 138.453 |
| 2 | 1.4773 | 1.0160 | -1.4891 | 1.0168 | 70.110 |
| 3 | 1.6168 | 1.0204 | -1.6321 | 1.0216 | 36.016 |
| 4 | 1.7154 | 1.0234 | -1.7331 | 1.0249 | 19.009 |
| 5 | 1.7850 | 1.0254 | -1.8044 | 1.0272 | 10.525 |

## The Python

```python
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
```

Output (the first six lines are the table above, and the last is the result after 3000 epochs):

```
0 1.0 1.0 -1.0 1.0 275.4548
1 1.2797 1.0095 -1.2866 1.0099 138.453
2 1.4773 1.016 -1.4891 1.0168 70.1096
3 1.6168 1.0204 -1.6321 1.0216 36.0164
4 1.7154 1.0234 -1.7331 1.0249 19.0089
5 1.785 1.0254 -1.8044 1.0272 10.5245
final 1.9952 -0.1672 -2.0002 0.354 1.4181
```

## The graphs

![Data and fit](v_fit_data.png)

![Loss against epoch](v_fit_loss.png)

**How the graphs match the spreadsheet**

- **Loss graph.** The near-vertical drop at the left edge is the spreadsheet. Its loss column (275, 138, 70, 36, 19, 10.5) is the first six points of the curve, and the loss roughly halves each epoch. By epoch 10 the loss is 2.3. The long, nearly flat tail after that is the offsets $b_1$ and $b_2$ drifting slowly (from 1.03 toward −0.17 and 0.35), while the slopes are already close to their final values.
- **Data graph.** The dashed line is the model with the parameters from the last block of the spreadsheet (epoch 5): slopes 1.785 and −1.804, which is a V that is a little too shallow, with its point about 2 above zero (the sum of the two offsets, $b_1 + b_2 \approx 2$, at $x = 60$). The solid line is the same model after 3000 epochs: slopes 1.995 and −2.000, close to the ±2 in Anna's formula, with the point at $x = 60$.
- **Final loss.** 1.4. With noise of standard deviation 2, a model that matches the true V would have a loss near $\tfrac12 \cdot 2^2 = 2$. The fitted loss is a little lower than that because the model also follows some of the noise in these 21 points.
