import sys
import numpy as np
import matplotlib.pyplot as plt

# System: x' = A x, with A = [[0, 1], [-kp, -kd]], kp = 2, kd = 3
A = np.array([[0.0, 1.0], [-2.0, -3.0]])
lams = np.array([-1.0, -2.0])
v1 = np.array([-1.0, 1.0])
v2 = np.array([1.0, -2.0])
P = np.column_stack([v1, v2])
P_inv = np.linalg.inv(P)

V1_COLOR = "tab:blue"
V2_COLOR = "tab:red"
LIM = 4  # axes run from -LIM to LIM


def make_axes(ax):
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\dot{x}$")
    ax.axhline(0, color="black", linewidth=1)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)


def draw_eigen_line(ax, v, color):
    """Dashed line through the origin along v, clipped to the axes box."""
    t = LIM / np.max(np.abs(v))
    pts = np.array([-t * v, t * v])
    ax.plot(pts[:, 0], pts[:, 1], linestyle="--", color=color, linewidth=1.5)


def draw_eigen_arrow(ax, v, color, scale=1.0, label=None):
    end = scale * v
    ax.annotate(
        "",
        xy=end,
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2),
    )
    if label:
        offset = 0.3 * end / np.linalg.norm(end)
        ax.text(end[0] + offset[0], end[1] + offset[1], label, color=color, fontsize=11, ha="center")


def trajectory_points(x0, t_max=6, n=300):
    """Exact solution x(t) = P diag(e^{lambda t}) P^{-1} x0."""
    c = P_inv @ x0
    t = np.linspace(0, t_max, n)
    x = P @ (c[:, None] * np.exp(lams[:, None] * t))
    return x[0], x[1]


def step1():
    fig, ax = plt.subplots(figsize=(6, 6))
    make_axes(ax)

    draw_eigen_line(ax, v1, V1_COLOR)
    draw_eigen_line(ax, v2, V2_COLOR)
    draw_eigen_arrow(ax, v1, V1_COLOR, label=r"$\vec v_1,\ \lambda_1=-1$")
    draw_eigen_arrow(ax, v2, V2_COLOR, label=r"$\vec v_2,\ \lambda_2=-2$")

    ax.set_title("Step 1: Eigenvectors")
    fig.tight_layout()
    return fig


def step2():
    fig, ax = plt.subplots(figsize=(6, 6))
    make_axes(ax)

    draw_eigen_line(ax, v1, V1_COLOR)
    draw_eigen_line(ax, v2, V2_COLOR)
    draw_eigen_arrow(ax, v1, V1_COLOR)
    draw_eigen_arrow(ax, v2, V2_COLOR)

    # Generic trajectories (gray) from a ring of initial conditions
    for th in np.linspace(0, 2 * np.pi, 13)[:-1]:
        x0 = 2.5 * np.array([np.cos(th), np.sin(th)])
        xs, ys = trajectory_points(x0)
        ax.plot(xs, ys, color="gray", linewidth=1)

    # Trajectories starting at v1 and v2, scaled up for visibility
    s = 2.5
    for x0, color in [(s * v1, V1_COLOR), (s * v2 / 2, V2_COLOR)]:
        xs, ys = trajectory_points(x0)
        ax.plot(xs, ys, color=color, linewidth=2.5)
        ax.plot(x0[0], x0[1], "o", color=color)

    ax.set_title("Step 2: Trajectories")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    steps = sys.argv[1:] or ["Step1", "Step2"]
    figs = {"Step1": step1, "Step2": step2}
    for name in steps:
        if name in figs:
            figs[name]()
    plt.show()
