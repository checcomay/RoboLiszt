from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

tau = np.linspace(0.0, 1.0, 1000)

# 1. Polinomio cubico: s = 3t^2 - 2t^3
s_cub = 3 * tau**2 - 2 * tau**3
v_cub = 6 * tau - 6 * tau**2
a_cub = 6 - 12 * tau

# 2. Profilo trapezoidale LSPB (tc = 0.25)
tc = 0.25
vc = 1.0 / (1.0 - tc)
ac = vc / tc
s_trap = np.where(
    tau < tc,
    0.5 * ac * tau**2,
    np.where(
        tau <= 1.0 - tc,
        0.5 * ac * tc**2 + vc * (tau - tc),
        1.0 - 0.5 * ac * (1.0 - tau) ** 2,
    ),
)
v_trap = np.where(
    tau < tc,
    ac * tau,
    np.where(tau <= 1.0 - tc, vc, ac * (1.0 - tau)),
)
a_trap = np.where(
    tau < tc,
    ac,
    np.where(tau <= 1.0 - tc, 0.0, -ac),
)

# 3. Polinomio quintico a minimo jerk (RoboLiszt): s = 10t^3 - 15t^4 + 6t^5
s_qui = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
v_qui = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
a_qui = 60 * tau - 180 * tau**2 + 120 * tau**3

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
curves = [
    ("Cubico ($C^1$)", (s_cub, v_cub, a_cub), "--", "#1f77b4"),
    ("Trapezoidale LSPB ($t_c=0{,}25$)", (s_trap, v_trap, a_trap), ":", "#ff7f0e"),
    ("Quintico minimo jerk ($C^2$, RoboLiszt)", (s_qui, v_qui, a_qui), "-", "#2ca02c"),
]
titles = [
    r"Posizione normalizzata $s(\tau)$",
    r"Velocità $\dot{s}(\tau)$",
    r"Accelerazione $\ddot{s}(\tau)$",
]

for idx, ax in enumerate(axes):
    for label, vals, ls, color in curves:
        ax.plot(tau, vals[idx], linestyle=ls, color=color, lw=2.0, label=label)
    ax.set_title(titles[idx], fontsize=10)
    ax.set_xlabel(r"Tempo normalizzato $\tau = t/T$")
    ax.grid(True, alpha=0.3)

axes[0].legend(fontsize=8, loc="upper left")
plt.tight_layout()

out = Path("docs/images/planning/trajectory_profiles.png")
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=200, bbox_inches="tight")
print(f"Salvata: {out}")
