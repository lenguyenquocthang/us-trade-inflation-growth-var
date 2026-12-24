"""Figures for the VAR study (reads results/var_results.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.loads(Path("results/var_results.json").read_text())
out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
names = ["ΔEX", "GDPG", "ΔICP", "ΔIM"]
P, lo, hi = (np.array(R["irf"][k]) for k in ("point", "lo95", "hi95"))
fig, ax = plt.subplots(4, 4, figsize=(10, 7), sharex=True, sharey="row")
for i in range(4):
    for j in range(4):
        a = ax[i, j]
        a.fill_between(range(11), lo[:, i, j], hi[:, i, j], color="#327F76", alpha=.2, lw=0)
        a.plot(P[:, i, j], color="#327F76"); a.axhline(0, color="k", lw=.7)
        if i == 0: a.set_title(f"shock: {names[j]}")
        if j == 0: a.set_ylabel(names[i])
fig.suptitle("Orthogonalised impulse responses, 95% bootstrap bands (order: ΔEX, GDPG, ΔICP, ΔIM)")
fig.tight_layout(); fig.savefig(out / "fig1_irf.png", dpi=170)
