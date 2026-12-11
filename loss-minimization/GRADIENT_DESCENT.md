# Gradient descent for a single neuron, with and without ReLU

Files in this folder:

| File | What it is |
|---|---|
| `gradient_descent.py` | The algorithm in Python (numpy + matplotlib). Prints the first 5 updates and writes the two plots. |
| `gradient_descent_5_iterations.xlsx` | The first 5 updates of m and b as live Excel formulas, same layout as the class notes. |
| `make_spreadsheet.py` | Writes the spreadsheet (needs `openpyxl`). |
| `linear_wall.png`, `relu_clamped.png` | Data with the fit, and loss against epoch. |

## 1. Setup

The data is N pairs $(x_i, y_i)$. One neuron has two parameters, a slope $m$ and an intercept $b$. It computes a weighted input

$$z_i = m x_i + b$$

and then an output $a_i = f(z_i)$, where $f$ is the activation function. With no activation, $a_i = z_i$. With a ReLU, $a_i = \operatorname{ReLU}(z_i) = \max(0, z_i)$.

The loss is the mean squared error with a factor of ½:

$$L = \frac{1}{2N}\sum_i (y_i - a_i)^2$$

The ½ cancels the 2 that comes from differentiating the square, so the gradients below have no factor of 2. This is the same convention as the class spreadsheet and Python code (without the ½, the factor of 2 is absorbed into the learning rate).

## 2. Single neuron, no activation

Here $a_i = z_i = m x_i + b$.

**Derivatives.** The chain rule splits each gradient into a part for the loss and a part for the neuron:

$$\frac{\partial L}{\partial m} = \frac{1}{N}\sum_i \underbrace{\frac{\partial L_i}{\partial a_i}}_{-(y_i - a_i)}\;\underbrace{\frac{\partial a_i}{\partial z_i}}_{1}\;\underbrace{\frac{\partial z_i}{\partial m}}_{x_i} = -\frac{1}{N}\sum_i (y_i - m x_i - b)\,x_i$$

$$\frac{\partial L}{\partial b} = \frac{1}{N}\sum_i \underbrace{-(y_i - a_i)}_{\partial L_i/\partial a_i}\;\underbrace{1}_{\partial a_i/\partial z_i}\;\underbrace{1}_{\partial z_i/\partial b} = -\frac{1}{N}\sum_i (y_i - m x_i - b)$$

**Update.** Move each parameter a small step against its gradient, with learning rate $\alpha$:

$$m \leftarrow m - \alpha\,\frac{\partial L}{\partial m} \qquad\qquad b \leftarrow b - \alpha\,\frac{\partial L}{\partial b}$$

**Algorithm.** (1) Choose a starting $m$ and $b$. (2) Compute $z_i$ for every point. (3) Compute the loss. (4) Compute the two gradients. (5) Update $m$ and $b$. (6) Repeat for a fixed number of epochs.

**Where it ends.** Setting both derivatives to zero gives the least-squares answer in closed form,

$$m = \frac{\overline{xy} - \bar x\,\bar y}{\overline{xx} - \bar x^2}, \qquad b = \bar y - m\bar x,$$

and gradient descent approaches this value. The code checks this against `np.polyfit`.

**Centering $x$.** If the $x$ values are far from zero, a small change in $m$ moves the predictions a lot, so the learning rate has to be tiny and convergence is slow (and $\alpha = 0.05$ diverges on the raw wall data). Subtracting the mean, $\hat x = x - \bar x$, fixes this. The fitted intercept $\hat b$ is then the height of the line at the middle of the data, and in the original units $b = \hat b - m\bar x$.

### Worked first step (wall data, $\alpha = 0.05$, start $m = b = 0$)

The wall data has 24 points with $\bar x = 9.667$ and $\bar y = 12.6875$.

- At $m = b = 0$ every $z_i = 0$, so the error is just $y_i$.
- $\partial L/\partial b = -\overline{y} = -12.6875$, so $b = 0 + 0.05 \times 12.6875 = 0.6344$.
- $\partial L/\partial m = -\overline{\hat x\, y} = 15.646$, so $m = 0 - 0.05 \times 15.646 = -0.7823$.

The first 5 updates (these are the numbers in the spreadsheet):

| Epoch | m | b | Loss |
|---|---|---|---|
| 0 | 0 | 0 | 125.776 |
| 1 | -0.7823 | 0.6344 | 106.701 |
| 2 | -1.4353 | 1.2370 | 91.795 |
| 3 | -1.9804 | 1.8096 | 79.952 |
| 4 | -2.4353 | 2.3535 | 70.385 |
| 5 | -2.8151 | 2.8702 | 62.533 |

After 200 epochs: $m = -4.7332$, $\hat b = 12.6871$, loss 8.262. In the original $x$ this is $y = -4.7332\,x + 58.441$. `np.polyfit` gives slope -4.7332 and intercept 58.442.

![Linear fit and loss](linear_wall.png)

## 3. Single neuron with a ReLU on the output

Now $a_i = \operatorname{ReLU}(z_i)$ with $z_i = m x_i + b$. The loss is the same, but there is one more link in the chain:

$$\frac{\partial L}{\partial m} = \frac{1}{N}\sum_i \underbrace{-(y_i - a_i)}_{\partial L_i/\partial a_i}\;\underbrace{\operatorname{ReLU}'(z_i)}_{\partial a_i/\partial z_i}\;\underbrace{x_i}_{\partial z_i/\partial m} \qquad
\frac{\partial L}{\partial b} = \frac{1}{N}\sum_i -(y_i - a_i)\,\operatorname{ReLU}'(z_i)$$

$$\operatorname{ReLU}'(z) = \begin{cases} 1 & z \ge 0 \\ 0 & z < 0 \end{cases}$$

The update rule is unchanged. The only difference from section 2 is the factor $\operatorname{ReLU}'(z_i)$:

- A point with $z_i \ge 0$ (active) contributes exactly what it did without the ReLU.
- A point with $z_i < 0$ (inactive) has output 0 and contributes nothing to either gradient. It cannot pull $m$ or $b$ while it stays inactive.

Two consequences:

- The ReLU lets the neuron fit data that is flat at zero. A straight line cannot follow a flat section and a slope at once, so on such data the ReLU fits much better.
- If $z_i < 0$ for every point, both gradients are 0 and the neuron stops learning. Starting at $m = b = 0$ avoids this here.

**Which data.** On the wall data, every prediction stays above zero (the smallest data value is 1), so $\operatorname{ReLU}'(z) = 1$ for every point and the ReLU gives exactly the same fit as section 2. To show the ReLU doing something, this section uses a small made-up data set (13 points, not measured) that falls with $x$ and is flat at 0 from $x = 6$ on. Its values are in `gradient_descent.py` as `Y_CLAMP`. $x$ is centered by subtracting 6.

### Worked first step ($\alpha = 0.05$, start $m = b = 0$)

- At $m = b = 0$ every $z_i = 0$, which counts as active, so all 13 points contribute.
- $\partial L/\partial b = -\bar y = -3.277$, so $b = 0.1638$. $\partial L/\partial m = 14.138$, so $m = -0.7069$.
- At epoch 1, $z_i = -0.7069\,\hat x_i + 0.1638$ is negative for the 6 points with $x \ge 7$. The flat points are already predicted as 0, so they stop contributing, and the 7 remaining points (x from 0 to 6) set the slope and intercept.

| Epoch | m | b | Loss | Active points |
|---|---|---|---|---|
| 0 | 0 | 0 | 14.286 | 13 |
| 1 | -0.7069 | 0.1638 | 5.698 | 7 |
| 2 | -1.1532 | 0.2662 | 2.279 | 7 |
| 3 | -1.4350 | 0.3297 | 0.918 | 7 |
| 4 | -1.6130 | 0.3688 | 0.376 | 7 |
| 5 | -1.7256 | 0.3924 | 0.160 | 7 |

After 300 epochs: $m = -1.992$, $\hat b = 0.120$, loss 0.0074. The loss does not reach 0 because the made-up data has a little noise on the sloped part.

![ReLU fit and loss](relu_clamped.png)

## 4. The spreadsheet

`gradient_descent_5_iterations.xlsx` has three sheets:

- **Linear (wall data)** and **ReLU (clamped data)** use the layout from the notes: one column per data point, and one block per epoch with the rows *Epoch (m, b)*, *guess*, *db*, *dm* and *loss*. The ReLU sheet adds a row for $a = \operatorname{ReLU}(z)$, and its *db* row multiplies by `IF(z>=0,1,0)`.
- **Summary** lists m, b and the loss for epochs 0 to 5, plus the intercept in the original $x$ units.

Each new $m$ and $b$ is `previous − learning rate × AVERAGE(dm row)` (and `db row` for $b$). The yellow cells are inputs: the data, the learning rate, the $x$ mean and the starting $m$ and $b$. Changing any of them recalculates the sheet. I recalculated all formulas outside Excel and they match `gradient_descent.py` for every update shown above.

## 5. Running the Python

```bash
python3 gradient_descent.py        # numpy + matplotlib; prints the updates, writes both PNGs
python3 make_spreadsheet.py        # needs openpyxl; rewrites the .xlsx
```
