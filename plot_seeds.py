import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

S = json.load(open('seed_summary.json'))
COLOR = {"speck":"#1f77b4","speck64":"#0b3d91","simon":"#3aa83a","simon64":"#0b6b2f","present":"#ff7f0e","gift64":"#d62728"}
LABEL = {"speck":"Speck32/64 (ARX)","speck64":"Speck64/128 (ARX)","simon":"Simon32/64 (AND-RX)","simon64":"Simon64/128 (AND-RX)","present":"PRESENT-80 (SPN)","gift64":"GIFT-64-128 (SPN)"}
ORDER = ["speck","speck64","simon","simon64","present","gift64"]

fig, ax = plt.subplots(figsize=(10.2, 5.6))
for c in ORDER:
    rounds = sorted(int(r) for r in S[c])
    mlp  = [S[c][str(r)]['mlp_mean']/100 for r in rounds]
    err  = [S[c][str(r)]['mlp_std']/100 for r in rounds]
    base = [S[c][str(r)]['base_mean']/100 for r in rounds]
    ax.errorbar(rounds, mlp, yerr=err, color=COLOR[c], lw=2.0, marker="o", ms=5, capsize=2.5, zorder=3)
    ax.plot(rounds, base, "--", color=COLOR[c], lw=1.3, marker="s", ms=4, alpha=0.55, zorder=2)

ax.axhline(0.5, color="gray", ls=":", lw=1.2, zorder=1)
ax.set_xscale("log", base=2)
ax.set_xticks([2,3,4,5,6,7,10,20,30,44])
ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v,_: f"{int(round(v))}"))
ax.set_xlim(1.9, 50); ax.set_ylim(0.47, 1.02)
ax.set_xlabel("rounds (log scale)"); ax.set_ylabel("held-out accuracy")
ax.set_title("Learned distinguisher by cipher family: ARX vs AND-RX vs SPN")
ax.grid(alpha=0.25)

cph = [Line2D([0],[0], color=COLOR[c], lw=2.4, label=LABEL[c]) for c in ORDER]
sty = [Line2D([0],[0], color="0.25", lw=2.0, marker="o", ms=5, label="MLP (tiny), mean ± std over 3 seeds"),
       Line2D([0],[0], color="0.25", lw=1.3, ls="--", marker="s", ms=4, alpha=0.7, label="per-bit baseline"),
       Line2D([0],[0], color="gray", lw=1.2, ls=":", label="balanced chance (0.5)")]
l1 = ax.legend(handles=cph, title="cipher", loc="upper left", bbox_to_anchor=(1.02,1.0), fontsize=9, title_fontsize=9, frameon=False)
ax.add_artist(l1)
ax.legend(handles=sty, title="method", loc="lower left", bbox_to_anchor=(1.02,0.0), fontsize=8.5, title_fontsize=9, frameon=False)
fig.savefig("accuracy.png", dpi=190, bbox_inches="tight")
print("wrote accuracy.png")
