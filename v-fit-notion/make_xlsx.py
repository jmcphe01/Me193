# Writes v_fit_5_iterations.xlsx (formulas plus their calculated values). Needs xlsxwriter, numpy.
import numpy as np
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name as col

x = np.arange(20, 101, 4.0)
y = np.round(2 * np.abs(x - 60) + np.random.default_rng(0).normal(0, 2, len(x)), 1)
xc = x - 60
lr = 0.001
n = len(x)
first, last = col(1), col(n)

wb = xlsxwriter.Workbook("v_fit_5_iterations.xlsx")
ws = wb.add_worksheet("V fit")
ws.write("A1", "X")
ws.write("A2", "X - 60")
ws.write("A3", "Y")
ws.write("A4", "learning rate")
ws.write("B4", lr)
for i in range(n):
    c = col(1 + i)
    ws.write(f"{c}1", float(x[i]))
    ws.write_formula(f"{c}2", f"={c}1-60", None, float(xc[i]))
    ws.write(f"{c}3", float(y[i]))
for j, h in enumerate(["m1", "b1", "m2", "b2"]):
    ws.write(4, 1 + j, h)

p = [1.0, 1.0, -1.0, 1.0]                       # m1 b1 m2 b2 (starting guess)
prev = None
for k in range(6):
    r = 6 + 10 * k                               # first row of this epoch's block (1-based)
    z1 = p[0] * xc + p[1]
    z2 = p[2] * xc + p[3]
    guess = np.maximum(z1, 0) + np.maximum(z2, 0)
    db1 = -(y - guess) * (z1 >= 0)
    db2 = -(y - guess) * (z2 >= 0)
    ws.write(f"A{r}", f"epoch {k}")
    for j, name in enumerate("BCDE"):
        if k == 0:
            ws.write(f"{name}{r}", p[j])
        else:
            q = prev                            # first row of the previous block
            grad_row = {0: q + 5, 1: q + 4, 2: q + 7, 3: q + 6}[j]   # dm1, db1, dm2, db2
            ws.write_formula(f"{name}{r}", f"={name}{q}-$B$4*AVERAGE({first}{grad_row}:{last}{grad_row})", None, p[j])
    for off, label in enumerate(["z1 = m1*x + b1", "z2 = m2*x + b2", "guess = max(z1,0) + max(z2,0)",
                                 "db1", "dm1", "db2", "dm2", "loss"], start=1):
        ws.write(f"A{r + off}", label)
    for i in range(n):
        c = col(1 + i)
        ws.write_formula(f"{c}{r+1}", f"=$B${r}*{c}$2+$C${r}", None, float(z1[i]))
        ws.write_formula(f"{c}{r+2}", f"=$D${r}*{c}$2+$E${r}", None, float(z2[i]))
        ws.write_formula(f"{c}{r+3}", f"=MAX({c}{r+1},0)+MAX({c}{r+2},0)", None, float(guess[i]))
        ws.write_formula(f"{c}{r+4}", f"=-({c}$3-{c}{r+3})*IF({c}{r+1}>=0,1,0)", None, float(db1[i]))
        ws.write_formula(f"{c}{r+5}", f"={c}{r+4}*{c}$2", None, float((db1 * xc)[i]))
        ws.write_formula(f"{c}{r+6}", f"=-({c}$3-{c}{r+3})*IF({c}{r+2}>=0,1,0)", None, float(db2[i]))
        ws.write_formula(f"{c}{r+7}", f"={c}{r+6}*{c}$2", None, float((db2 * xc)[i]))
    ws.write_formula(f"B{r+8}", f"=SUMXMY2({first}$3:{last}$3,{first}{r+3}:{last}{r+3})/(2*COUNT({first}$3:{last}$3))",
                     None, float(0.5 * np.mean((y - guess) ** 2)))
    p = [p[0] - lr * np.mean(db1 * xc), p[1] - lr * np.mean(db1),
         p[2] - lr * np.mean(db2 * xc), p[3] - lr * np.mean(db2)]
    prev = r
wb.close()
