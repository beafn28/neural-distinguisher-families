import argparse
import csv
from pathlib import Path

def load(paths):
    rows = []
    for p in paths:
        with Path(p).open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    return rows

def build_table(rows):

    index = {}
    for r in rows:
        index.setdefault((r["cipher"], int(r["rounds"])), {})[r["method"]] = r
    table = []
    for (cipher, rounds) in sorted(index):
        m = index[(cipher, rounds)]
        base = m.get("bit_baseline")
        mlp = m.get("tiny_mlp")
        base_acc = float(base["accuracy"]) if base else float("nan")
        mlp_acc = float(mlp["accuracy"]) if mlp else float("nan")
        mlp_fpr = float(mlp["fpr"]) if mlp else float("nan")
        shuffled = (mlp or base or {}).get("shuffled_labels", "")
        table.append(dict(cipher=cipher, rounds=rounds, baseline=base_acc,
                          mlp=mlp_acc, gain=mlp_acc - base_acc, mlp_fpr=mlp_fpr,
                          shuffled=shuffled))
    return table

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="one or more metrics.csv")
    parser.add_argument("--markdown", type=Path, help="also write a .md table")
    args = parser.parse_args()
    table = build_table(load(args.csv))
    if not table:
        parser.error("no measurements found")

    header = f"{'cipher':<9} {'rounds':>6} {'baseline':>9} {'MLP':>8} {'gain':>8} {'MLP fpr':>8}"
    print(header)
    print("-" * len(header))
    for t in table:
        flag = "  (labels shuffled)" if str(t["shuffled"]).lower() == "true" else ""
        print(f"{t['cipher']:<9} {t['rounds']:>6} {t['baseline']*100:>8.4f}% "
              f"{t['mlp']*100:>7.4f}% {t['gain']*100:>+7.4f}% {t['mlp_fpr']*100:>7.4f}%{flag}")

    if args.markdown:
        lines = ["| cipher | rounds | baseline | MLP | gain | MLP fpr |",
                 "|---|---:|---:|---:|---:|---:|"]
        for t in table:
            lines.append(f"| {t['cipher']} | {t['rounds']} | {t['baseline']*100:.4f}% | "
                         f"{t['mlp']*100:.4f}% | {t['gain']*100:+.4f}% | {t['mlp_fpr']*100:.4f}% |")
        args.markdown.write_text("\n".join(lines) + "\n")
        print(f"\n[=^..^=] wrote {args.markdown}")

if __name__ == "__main__":
    main()
