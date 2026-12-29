"""
Numerical solution of Malthus, logistic and Lotka-Volterra models
with Euler, 2nd-order Taylor and classical 4th-order Runge-Kutta (RK4).

Author: Bolortsetseg Tserendorj (2026). Licence: MIT.

Run:  python3 lotka_volterra_note.py
Outputs figures to ./figs and prints the error / order tables.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

# ---------------------------------------------------------------- integrators
# Each model supplies f(y) (right-hand side) and J(y) (Jacobian, for Taylor-2).
# All three models are autonomous, so dy/dt = f(y) and y'' = J(y) f(y).

def euler_step(f, J, y, h):
    return y + h * f(y)

def taylor2_step(f, J, y, h):
    fy = f(y)
    return y + h * fy + 0.5 * h**2 * (J(y) @ fy)

def rk4_step(f, J, y, h):
    k1 = f(y)
    k2 = f(y + 0.5 * h * k1)
    k3 = f(y + 0.5 * h * k2)
    k4 = f(y + h * k3)
    return y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

METHODS = {"Euler": euler_step, "Taylor-2": taylor2_step, "RK4": rk4_step}

def solve(step, f, J, y0, T, h):
    n = int(round(T / h))
    t = np.linspace(0.0, n * h, n + 1)
    Y = np.empty((n + 1, len(y0)))
    Y[0] = y0
    for i in range(n):
        Y[i + 1] = step(f, J, Y[i], h)
    return t, Y

# ---------------------------------------------------------------- models
# 1) Malthus: N' = r N
r_m, N0_m, T_m = 0.5, 10.0, 10.0
f_m = lambda y: np.array([r_m * y[0]])
J_m = lambda y: np.array([[r_m]])
exact_m = lambda t: N0_m * np.exp(r_m * t)

# 2) Logistic: N' = r N (1 - N/K)
r_l, K_l, N0_l, T_l = 0.5, 100.0, 10.0, 20.0
f_l = lambda y: np.array([r_l * y[0] * (1 - y[0] / K_l)])
J_l = lambda y: np.array([[r_l * (1 - 2 * y[0] / K_l)]])
exact_l = lambda t: K_l / (1 + (K_l / N0_l - 1) * np.exp(-r_l * t))

# 3) Lotka-Volterra: x' = a x - b x y,  y' = d x y - g y
a, b, g, d = 1.0, 0.1, 1.5, 0.075
x0, y0, T_lv = 10.0, 5.0, 50.0
f_lv = lambda u: np.array([a * u[0] - b * u[0] * u[1], d * u[0] * u[1] - g * u[1]])
J_lv = lambda u: np.array([[a - b * u[1], -b * u[0]], [d * u[1], d * u[0] - g]])
V = lambda x, y: d * x - g * np.log(x) + b * y - a * np.log(y)   # conserved

# high-accuracy reference for LV
ref = solve_ivp(lambda t, u: f_lv(u), (0, T_lv), [x0, y0], method="DOP853",
                rtol=1e-13, atol=1e-13, dense_output=True)

# ---------------------------------------------------------------- convergence
hs = [0.2, 0.1, 0.05, 0.025, 0.0125]

def conv_table(f, J, y0v, T, exact_end):
    out = {}
    for name, step in METHODS.items():
        errs = []
        for h in hs:
            _, Y = solve(step, f, J, np.array(y0v), T, h)
            errs.append(np.linalg.norm(Y[-1] - exact_end))
        errs = np.array(errs)
        orders = np.log2(errs[:-1] / errs[1:])
        out[name] = (errs, orders)
    return out

tables = {
    "Malthus (t=10)": conv_table(f_m, J_m, [N0_m], T_m, np.array([exact_m(T_m)])),
    "Logistic (t=20)": conv_table(f_l, J_l, [N0_l], T_l, np.array([exact_l(T_l)])),
    "Lotka-Volterra (t=10)": conv_table(f_lv, J_lv, [x0, y0], 10.0, ref.sol(10.0)),
}

for title, tab in tables.items():
    print(f"\n=== {title}: error at final time ===")
    print("h        " + "  ".join(f"{m:>12}" for m in METHODS))
    for i, h in enumerate(hs):
        print(f"{h:<8} " + "  ".join(f"{tab[m][0][i]:12.3e}" for m in METHODS))
    print("observed order (last refinement): " +
          ", ".join(f"{m} {tab[m][1][-1]:.2f}" for m in METHODS))

# ---------------------------------------------------------------- figures
cols = {"Euler": "#c0392b", "Taylor-2": "#e67e22", "RK4": "#2c6fbb"}

# Fig 1: Malthus + logistic solutions at h = 0.5
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
h = 0.5
tt = np.linspace(0, T_m, 400)
ax[0].plot(tt, exact_m(tt), "k-", lw=2, label="exact")
for m, s in METHODS.items():
    t, Y = solve(s, f_m, J_m, np.array([N0_m]), T_m, h)
    ax[0].plot(t, Y[:, 0], "o--", ms=3, color=cols[m], label=m)
ax[0].set(title="Malthus  N' = rN  (r=0.5, h=0.5)", xlabel="t", ylabel="N(t)")
ax[0].legend()
tt = np.linspace(0, T_l, 400)
ax[1].plot(tt, exact_l(tt), "k-", lw=2, label="exact")
for m, s in METHODS.items():
    t, Y = solve(s, f_l, J_l, np.array([N0_l]), T_l, h)
    ax[1].plot(t, Y[:, 0], "o--", ms=3, color=cols[m], label=m)
ax[1].axhline(K_l, color="gray", ls=":", label="K = 100")
ax[1].set(title="Logistic  N' = rN(1-N/K)  (h=0.5)", xlabel="t", ylabel="N(t)")
ax[1].legend()
fig.tight_layout(); fig.savefig("figs/fig1_malthus_logistic.png", dpi=150); fig.savefig("figs/fig1_malthus_logistic.pdf"); plt.close(fig)

# Fig 2: convergence log-log
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for k, (title, tab) in enumerate(tables.items()):
    for m in METHODS:
        ax[k].loglog(hs, tab[m][0], "o-", color=cols[m], label=m)
    hh = np.array(hs)
    for p, ls in [(1, ":"), (2, "-."), (4, "--")]:
        base = tab["Euler" if p == 1 else ("Taylor-2" if p == 2 else "RK4")][0][0]
        ax[k].loglog(hh, base * (hh / hh[0]) ** p, ls, color="gray", lw=1)
    ax[k].set(title=title, xlabel="step size h", ylabel="|error| at final time")
    ax[k].set_xticks(hs); ax[k].set_xticklabels([str(v) for v in hs], fontsize=8)
    ax[k].minorticks_off()
    ax[k].legend()
fig.suptitle("Convergence: grey reference slopes 1, 2, 4")
fig.tight_layout(); fig.savefig("figs/fig2_convergence.png", dpi=150); fig.savefig("figs/fig2_convergence.pdf"); plt.close(fig)

# Fig 3: LV time series + phase portrait (h = 0.05)
h = 0.05
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
tt = np.linspace(0, T_lv, 3000)
R = ref.sol(tt)
ax[0].plot(tt, R[0], "k-", lw=1.5, label="prey x (reference)")
ax[0].plot(tt, R[1], "k--", lw=1.5, label="predator y (reference)")
t, Y = solve(rk4_step, f_lv, J_lv, np.array([x0, y0]), T_lv, h)
ax[0].plot(t, Y[:, 0], color=cols["RK4"], lw=1, alpha=0.8, label="prey x (RK4)")
ax[0].plot(t, Y[:, 1], color="#27ae60", lw=1, alpha=0.8, label="predator y (RK4)")
ax[0].set(title="Lotka-Volterra time series (RK4, h=0.05)", xlabel="t", ylabel="population")
ax[0].legend(fontsize=9)
for m, s in METHODS.items():
    t, Y = solve(s, f_lv, J_lv, np.array([x0, y0]), T_lv, h)
    ax[1].plot(Y[:, 0], Y[:, 1], color=cols[m], lw=1, label=m)
ax[1].plot(R[0], R[1], "k:", lw=1, label="reference")
ax[1].plot(g / d, a / b, "k*", ms=12, label="equilibrium (γ/δ, α/β)")
ax[1].set(title="Phase portrait, t ∈ [0, 50], h = 0.05", xlabel="prey x", ylabel="predator y")
ax[1].set_xlim(0, 90); ax[1].set_ylim(0, 60)
ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig("figs/fig3_lv_phase.png", dpi=150); fig.savefig("figs/fig3_lv_phase.pdf"); plt.close(fig)

# Fig 4: conserved quantity drift
fig, ax = plt.subplots(figsize=(8, 4.2))
V0 = V(x0, y0)
print("\n=== LV conserved quantity: max |V - V0| over t in [0,50] ===")
for m, s in METHODS.items():
    for h, ls in [(0.05, "-"), (0.01, "--")]:
        t, Y = solve(s, f_lv, J_lv, np.array([x0, y0]), T_lv, h)
        dv = np.abs(V(Y[:, 0], Y[:, 1]) - V0)
        print(f"{m:9s} h={h:<5} max|dV| = {dv.max():.3e}   final |dV| = {dv[-1]:.3e}")
        ax.semilogy(t[1:], dv[1:] + 1e-17, ls, color=cols[m], lw=1,
                    label=f"{m}, h={h}")
ax.set(title="Drift of conserved quantity V(x,y)", xlabel="t", ylabel="|V(t) - V(0)|")
ax.legend(fontsize=9, ncol=3)
fig.tight_layout(); fig.savefig("figs/fig4_invariant.png", dpi=150); fig.savefig("figs/fig4_invariant.pdf"); plt.close(fig)

print(f"\nV0 = {V0:.6f}; equilibrium = ({g/d:.2f}, {a/b:.2f})")
# period estimate from reference: time between prey maxima
from scipy.signal import find_peaks
pk, _ = find_peaks(R[0])
print("prey peak times:", np.round(tt[pk], 3), "period ≈", np.round(np.diff(tt[pk]).mean(), 3))
print("small-oscillation period 2π/sqrt(αγ) =", round(2*np.pi/np.sqrt(a*g), 3))

# ---------------------------------------------------------------- tables and numbers as in the report
print("\n=== Table 2: E(0.1), E(0.0125), observed order p ===")
for title, tab in tables.items():
    for m in METHODS:
        e, p = tab[m]
        print(f"{title:23s} {m:9s} {e[1]:.2e}  {e[4]:.2e}  {p[-1]:.2f}")

def drift(step, h):
    _, Y = solve(step, f_lv, J_lv, np.array([x0, y0]), T_lv, h)
    return np.abs(V(Y[:, 0], Y[:, 1]) - V0).max()

print("\n=== Table 3: maximum drift of the first integral, h = 0.05 and h = 0.01 ===")
for m, s in METHODS.items():
    print(f"{m:9s} {drift(s, 0.05):.1e}  {drift(s, 0.01):.1e}")

print("\n=== Numbers quoted in the text ===")
N_euler = solve(euler_step, f_m, J_m, np.array([N0_m]), T_m, 0.5)[1][-1, 0]
print(f"Malthus N(10), h=0.5: Euler {N_euler:.0f}, exact {exact_m(T_m):.0f}")
print(f"Malthus relative RK4 error, h=0.0125: {tables['Malthus (t=10)']['RK4'][0][-1] / exact_m(T_m):.0e}")
tt = np.linspace(0, T_lv, 500001)
X, P = ref.sol(tt)
px, py = find_peaks(X)[0], find_peaks(P)[0]
T = np.diff(tt[px]).mean()
print(f"Lotka-Volterra: x_max {X.max():.1f}, y_max {P.max():.1f}, lag {(tt[py[0]] - tt[px[0]]):.1f}, "
      f"period {T:.2f}, periods in [0,50] {T_lv / T:.1f}")
lv = tables["Lotka-Volterra (t=10)"]
print(f"Lotka-Volterra Euler error at t=10, h=0.2: {lv['Euler'][0][0]:.0f}")
print(f"RK4 drift ratio, h=0.05 to h=0.01: {drift(rk4_step, 0.05) / drift(rk4_step, 0.01):.0f}")
for m, p, cost in [("RK4", 4, 4), ("Euler", 1, 1)]:
    h = hs[-1] * (1e-3 / lv[m][0][-1]) ** (1 / p)      # E = C h^p, C from h = 0.0125
    print(f"{m}: error 1e-3 at t=10 needs h = {h:.2g}, {cost * 10 / h:.2g} evaluations")
