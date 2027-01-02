"""Draw the OOF bank's cover image from models.csv (2:1; the center square is the thumbnail)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "kaggle_push" / "oof_bank" / "models.csv").sort_values("oof_rmse")
FAM = {"LightGBM": "#4C9BE8", "XGBoost": "#F28E2B", "CatBoost": "#59A14F"}
colors = [next((c for k, c in FAM.items() if f.startswith(k)), "#B07AA1") for f in m.family]

fig = plt.figure(figsize=(12, 6), dpi=120, facecolor="#0F1B2D")
ax = fig.add_axes([0.06, 0.10, 0.88, 0.50], facecolor="#0F1B2D")
ax.bar(range(len(m)), m.oof_rmse - 100, bottom=100, color=colors, width=0.75)
stack = ax.axhline(101.65, color="#FFD166", lw=2, ls="--")
ax.set_ylim(100, 109)
ax.set_xticks([])
ax.tick_params(colors="#9FB3C8", labelsize=11)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_ylabel("OOF RMSE per model", color="#9FB3C8", fontsize=12)
fig.text(0.5, 0.86, "Honest KF42 OOF Bank", color="white", ha="center", fontsize=29, weight="bold")
fig.text(0.5, 0.76, f"{len(m)} level-1 models  ·  leak-scanned  ·  KFold(5, 42)", color="#C9D6E3",
         ha="center", fontsize=17)
fig.text(0.5, 0.67, "Rental price · stack-ready OOF + test predictions", color="#9FB3C8", ha="center", fontsize=13)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in list(FAM.values()) + ["#B07AA1"]] + [stack]
ax.legend(handles, list(FAM) + ["NN / KNN / other", "nested stack 101.65"], loc="upper left", frameon=False, labelcolor="#C9D6E3",
          fontsize=11, ncol=5)
out = ROOT / "model_pkg" / "oof_bank" / "dataset-cover-image.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print(out)
