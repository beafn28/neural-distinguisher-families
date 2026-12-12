import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

STYLE = {"tiny_mlp": dict(linestyle="-", marker="o", ms=5, lw=2.0, zorder=3),
         "bit_baseline": dict(linestyle="--", marker="s", ms=4, lw=1.3, alpha=0.55, zorder=2)}

COLOR = {"speck": "#1f77b4", "speck64": "#0b3d91",
         "simon": "#3aa83a", "simon64": "#0b6b2f",
         "present": "#ff7f0e", "gift64": "#d62728"}
LABEL = {"speck": "Speck32/64 (ARX)", "speck64": "Speck64/128 (ARX)",
         "simon": "Simon32/64 (AND-RX)", "simon64": "Simon64/128 (AND-RX)",
         "present": "PRESENT-80 (SPN)", "gift64": "GIFT-64-128 (SPN)"}
ORDER = ["speck", "speck64", "simon", "simon64", "present", "gift64"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+", help="one or more metrics.csv")
    parser.add_argument("--out", type=Path, default=Path("accuracy.png"))
    parser.add_argument("--title", default="Learned distinguisher by cipher family: ARX vs AND-RX vs SPN")
    args = parser.parse_args()

    rows = []
    for path in args.csv:
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    if not rows:
        parser.error("no measurements found")

    present_ciphers = {r["cipher"] for r in rows}
    ciphers = [c for c in ORDER if c in present_ciphers]
    ciphers += sorted(present_ciphers - set(ciphers))
    fallback = dict(zip(sorted(present_ciphers), plt.cm.tab10.colors))

    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    for cipher in ciphers:
        color = COLOR.get(cipher, fallback[cipher])
        for method in ("tiny_mlp", "bit_baseline"):
            sel = sorted((r for r in rows if r["cipher"] == cipher and r["method"] == method),
                         key=lambda r: int(r["rounds"]))
            if not sel:
                continue
            x = [int(r["rounds"]) for r in sel]
            y = [float(r["accuracy"]) for r in sel]
            if all("ci_low" in r and r["ci_low"] not in ("", None) for r in sel):
                err = [[max(0, a - float(r["ci_low"])) for a, r in zip(y, sel)],
                       [max(0, float(r["ci_high"]) - a) for a, r in zip(y, sel)]]
                ax.errorbar(x, y, yerr=err, capsize=3, color=color, **STYLE[method])
            else:
                ax.plot(x, y, color=color, **STYLE[method])

    ax.axhline(0.5, color="gray", linestyle=":", lw=1.2, zorder=1)

    all_rounds = sorted({int(r["rounds"]) for r in rows})
    ax.set_xscale("log", base=2)
    ticks = [t for t in (2, 3, 4, 5, 6, 7, 10, 20, 30, 44) if min(all_rounds) <= t <= max(all_rounds)]
    for t in (min(all_rounds), max(all_rounds)):
        if t not in ticks:
            ticks.append(t)
    ax.set_xticks(sorted(ticks))
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    ax.set_xlim(min(all_rounds) * 0.95, max(all_rounds) * 1.12)
    ax.set_ylim(0.47, 1.02)
    ax.set(xlabel="rounds (log scale)", ylabel="held-out accuracy", title=args.title)
    ax.grid(alpha=0.25, which="major")

    cipher_handles = [Line2D([0], [0], color=COLOR.get(c, fallback[c]), lw=2.4, label=LABEL.get(c, c))
                      for c in ciphers]
    style_handles = [
        Line2D([0], [0], color="0.25", lw=2.0, marker="o", ms=5, label="MLP (tiny)"),
        Line2D([0], [0], color="0.25", lw=1.3, ls="--", marker="s", ms=4, alpha=0.7, label="per-bit baseline"),
        Line2D([0], [0], color="gray", lw=1.2, ls=":", label="balanced chance (0.5)"),
    ]
    leg1 = ax.legend(handles=cipher_handles, title="cipher", loc="upper left",
                     bbox_to_anchor=(1.02, 1.0), fontsize=9, title_fontsize=9, frameon=False)
    ax.add_artist(leg1)
    ax.legend(handles=style_handles, title="method", loc="lower left",
              bbox_to_anchor=(1.02, 0.0), fontsize=9, title_fontsize=9, frameon=False)

    fig.savefig(args.out, dpi=190, bbox_inches="tight")
    print(f"[=^..^=] wrote {args.out}")


if __name__ == "__main__":
    main()
