"""Write gradient_descent_5_iterations.xlsx: the first 5 gradient-descent updates of m and b, in live formulas.

    python3 make_spreadsheet.py        (needs xlsxwriter)

Same layout as the notes' spreadsheet: one column per data point, and for each epoch a block with
    Epoch k   m_k  b_k      <- parameters (epoch 0 = the starting guess)
    guess     z = m*x + b   (and a = ReLU(z) on the ReLU sheet)
    db        per-point gradient for b
    dm        per-point gradient for m
    loss      1/(2N) * sum (y - a)^2
and the next epoch's m and b are  m - lr * AVERAGE(dm),  b - lr * AVERAGE(db).
Change the learning rate, the starting m and b, or the data and everything recalculates.

Every formula is saved together with its calculated value, so the numbers also show in viewers that do
not recalculate (Numbers, Quick Look, Notion previews); Excel recalculates them when the file opens.
"""
from pathlib import Path

import numpy as np
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name as col

from gradient_descent import X_CLAMP, X_WALL, Y_CLAMP, Y_WALL

HERE = Path(__file__).resolve().parent
EPOCHS = 5


def build_sheet(wb, ws, f, x, y, lr, m0, b0, shift, use_relu, note):
    n = len(x)
    c0, c1 = 1, n                                    # data columns B .. (B+n-1), zero-based 1..n
    first, last = col(c0), col(c1)
    xc = x - shift
    ws.write("B1", "m", f["head"])
    ws.write("C1", "b", f["head"])
    ws.write("A2", note, f["italic"])
    for r, label in ((3, "x"), (4, "x centred (x - mean)"), (5, "y"), (6, "learning rate"), (7, "x mean (subtracted)")):
        ws.write(f"A{r}", label, f["bold"])
    ws.write("B6", lr, f["input"])
    ws.write("B7", shift, f["input"])
    for i in range(n):
        c = col(c0 + i)
        ws.write(f"{c}3", float(x[i]), f["input"])
        ws.write_formula(f"{c}4", f"={c}3-$B$7", f["num"], float(xc[i]))
        ws.write(f"{c}5", float(y[i]), f["input"])

    row = 9
    rows_of = {}
    m, b = m0, b0
    for k in range(EPOCHS + 1):
        pr, zr = row, row + 1
        ar = row + 2 if use_relu else None
        dbr = row + (3 if use_relu else 2)
        dmr = dbr + 1
        lossr = dmr + 1
        rows_of[k] = (pr, lossr)
        ws.write(f"A{pr}", f"Epoch {k}" + ("  (starting guess)" if k == 0 else ""), f["head"])
        z = m * xc + b
        a = np.maximum(z, 0.0) if use_relu else z
        active = (z >= 0).astype(float) if use_relu else np.ones_like(z)
        db_pt = -(y - a) * active
        dm_pt = db_pt * xc
        if k == 0:
            ws.write(f"B{pr}", m, f["input"])
            ws.write(f"C{pr}", b, f["input"])
        else:
            ppr, _ = rows_of[k - 1]
            pdb, pdm = ppr + (3 if use_relu else 2), ppr + (4 if use_relu else 3)
            ws.write_formula(f"B{pr}", f"=B{ppr}-$B$6*AVERAGE({first}{pdm}:{last}{pdm})", f["num"], float(m))
            ws.write_formula(f"C{pr}", f"=C{ppr}-$B$6*AVERAGE({first}{pdb}:{last}{pdb})", f["num"], float(b))
        ws.write(f"A{zr}", "guess  z = m*x + b")
        if use_relu:
            ws.write(f"A{ar}", "a = ReLU(z)")
        ws.write(f"A{dbr}", "db  (per point)")
        ws.write(f"A{dmr}", "dm  (per point)")
        ws.write(f"A{lossr}", "loss")
        for i in range(n):
            c = col(c0 + i)
            ws.write_formula(f"{c}{zr}", f"=$B${pr}*{c}$4+$C${pr}", f["num"], float(z[i]))
            if use_relu:
                ws.write_formula(f"{c}{ar}", f"=MAX({c}{zr},0)", f["num"], float(a[i]))
                ws.write_formula(f"{c}{dbr}", f"=-({c}$5-{c}{ar})*IF({c}{zr}>=0,1,0)", f["num"], float(db_pt[i]))
            else:
                ws.write_formula(f"{c}{dbr}", f"=-({c}$5-{c}{zr})", f["num"], float(db_pt[i]))
            ws.write_formula(f"{c}{dmr}", f"={c}{dbr}*{c}$4", f["num"], float(dm_pt[i]))
        grow = ar if use_relu else zr
        loss = 0.5 * np.mean((y - a) ** 2)
        ws.write_formula(f"B{lossr}",
                         f"=SUMXMY2({first}$5:{last}$5,{first}{grow}:{last}{grow})/(2*COUNT({first}$5:{last}$5))",
                         f["numbold"], float(loss))
        m -= lr * dm_pt.mean()
        b -= lr * db_pt.mean()
        row = lossr + 2
    ws.set_column(0, 0, 24)
    ws.set_column(1, n, 10)
    ws.freeze_panes(0, 1)
    return rows_of


def build_summary(ws, f, name_rows, hists):
    ws.write("A1", "m and b after each update (x centred)", f["bold"])
    r = 3
    for (sheet, rows_of, shift), hist in zip(name_rows, hists):
        ws.write(r - 1, 0, sheet, f["bold"])
        r += 1
        for j, h in enumerate(["epoch", "m", "b", "loss", "b in original x  (b - m*mean)"]):
            ws.write(r - 1, j, h, f["head"])
        r += 1
        for k in range(EPOCHS + 1):
            pr, lossr = rows_of[k]
            _, m, b, loss, _ = hist[k]
            ws.write(r - 1, 0, k)
            ws.write_formula(r - 1, 1, f"='{sheet}'!B{pr}", f["num"], float(m))
            ws.write_formula(r - 1, 2, f"='{sheet}'!C{pr}", f["num"], float(b))
            ws.write_formula(r - 1, 3, f"='{sheet}'!B{lossr}", f["num"], float(loss))
            ws.write_formula(r - 1, 4, f"=C{r}-B{r}*'{sheet}'!$B$7", f["num"], float(b - m * shift))
            r += 1
        r += 1
    ws.set_column(0, 0, 22)
    ws.set_column(1, 3, 12)
    ws.set_column(4, 4, 30)


if __name__ == "__main__":
    from gradient_descent import gradient_descent

    out = HERE / "gradient_descent_5_iterations.xlsx"
    wb = xlsxwriter.Workbook(str(out))
    f = {
        "bold": wb.add_format({"bold": True}),
        "italic": wb.add_format({"italic": True}),
        "head": wb.add_format({"bold": True, "bg_color": "#D9E1F2"}),
        "input": wb.add_format({"bg_color": "#FFF2CC", "num_format": "0.0000"}),
        "num": wb.add_format({"num_format": "0.0000"}),
        "numbold": wb.add_format({"num_format": "0.0000", "bold": True}),
    }
    summary = wb.add_worksheet("Summary")
    lin = wb.add_worksheet("Linear (wall data)")
    rel = wb.add_worksheet("ReLU (clamped data)")
    mean = float(X_WALL.mean())
    r1 = build_sheet(wb, lin, f, X_WALL, Y_WALL, 0.05, 0.0, 0.0, mean, False,
                     "Single neuron, no activation. Yellow cells can be changed.")
    r2 = build_sheet(wb, rel, f, X_CLAMP, Y_CLAMP, 0.05, 0.0, 0.0, 6.0, True,
                     "Single neuron with ReLU. Illustrative data (not measured): it cannot go below zero. "
                     "Where z < 0 the point's gradient is 0.")
    h1 = gradient_descent(X_WALL - mean, Y_WALL, 0.05, EPOCHS)
    h2 = gradient_descent(X_CLAMP - 6.0, Y_CLAMP, 0.05, EPOCHS, use_relu=True)
    build_summary(summary, f, [("Linear (wall data)", r1, mean), ("ReLU (clamped data)", r2, 6.0)], [h1, h2])
    wb.close()
    print("wrote", out)
